/*
    Copyright (C) 2014-2026, Johannes Pekkila, Touko Puro, Miikka Vaisala.

    This file is part of Astaroth.

    Astaroth is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    Astaroth is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with Astaroth.  If not, see <http://www.gnu.org/licenses/>.
*/
/**
    cg-bench: one CG kernel (Ap = A p with the stencil Laplacian, plus the inner products p.Ap and r.z)
    in three variants:
      fused     stencil + DSL reductions in one kernel
      separate  the kernel writes p*Ap and r*z to fields, CUB sums them directly (+ MPI_Allreduce)
      two_dsl   the kernel writes Ap, a second DSL kernel does the reductions
    The stencil order is the STENCIL_ORDER hostdefine in DSL/solver.ac.

    Running: srun -n <num processes> <executable>   (reads cg-bench.conf from the working directory)
    Optional environment: CGBENCH_STEPS (timed iterations, default 100), CGBENCH_WARMUP (default 10)
*/
#include "astaroth.h"
#include "astaroth_utils.h"
#include "errchk.h"
#include "user_constants.h"

#if AC_MPI_ENABLED

#include <mpi.h>
#include <math.h>
#include <stdlib.h>
#include <vector>

extern "C" void cgbench_zero(double* d, const size_t count);
extern "C" void cgbench_cub_sum2(const double* a, const double* b, const size_t count, double* res);
extern "C" void cgbench_free(void);

static bool finalized = false;

void
acAbort(void)
{
    if (!finalized)
        MPI_Abort(acGridMPIComm(), EXIT_FAILURE);
}

static int
env_int(const char* name, const int fallback)
{
    const char* v = getenv(name);
    return v ? atoi(v) : fallback;
}

static double
rel_diff(const double a, const double b)
{
    const double s = fabs(a) > fabs(b) ? fabs(a) : fabs(b);
    return s > 0 ? fabs(a - b) / s : 0.0;
}

int
main(void)
{
    static_assert(sizeof(AcReal) == sizeof(double), "cg-bench assumes double precision");
    atexit(acAbort);

    int nprocs, pid;
    MPI_Init(NULL, NULL);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
    MPI_Comm_rank(MPI_COMM_WORLD, &pid);

    AcMeshInfo info;
    acLoadConfig("cg-bench.conf", &info);
    acPushToConfig(info, AC_ds,
                   (AcReal3){(2 * AC_REAL_PI) / info[AC_ngrid].x, (2 * AC_REAL_PI) / info[AC_ngrid].y,
                             (2 * AC_REAL_PI) / info[AC_ngrid].z});
    acPushToConfig(info, AC_MPI_comm_strategy, AC_MPI_COMM_STRATEGY_DUP_WORLD);
    acPushToConfig(info, AC_proc_mapping_strategy, AC_PROC_MAPPING_STRATEGY_MORTON);
    acPushToConfig(info, AC_decompose_strategy, AC_DECOMPOSE_STRATEGY_MORTON);
    acPushToConfig(info, AC_periodic_grid, (AcBool3){false, false, false});
    info.comm->handle = MPI_COMM_WORLD;

    if (nprocs > 8) {
        fprintf(stderr, "cg-bench: at most 8 processes (one node)\n");
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        return EXIT_FAILURE;
    }

#if AC_RUNTIME_COMPILATION
    const char* build_str = "-DBUILD_SAMPLES=OFF -DBUILD_STANDALONE=OFF -DBUILD_SHARED_LIBS=ON -DMPI_ENABLED=ON "
                            "-DOPTIMIZE_MEM_ACCESSES=ON -DOPTIMIZE_INPUT_PARAMS=ON -DBUILD_ACM=OFF";
    acCompile(build_str, info);
    acLoadLibrary(info);
    acLoadUtils(info);
#endif

    acGridInit(info);
    const Device device = acGridGetDevice();
    acDeviceSetInput(device, AC_laplace_sign, -1.0);

    const auto initcond_graph = acGetOptimizedDSLTaskGraph(initcond);
    const auto init_graph     = acGetOptimizedDSLTaskGraph(bench_init);
    const auto fused_graph    = acGetOptimizedDSLTaskGraph(bench_fused);
    const auto separate_graph = acGetOptimizedDSLTaskGraph(bench_separate);
    const auto two_dsl_graph  = acGetOptimizedDSLTaskGraph(bench_two_dsl);

    acGridExecuteTaskGraph(initcond_graph, 1);
    acGridExecuteTaskGraph(init_graph, 1);
    acGridSynchronizeStream(STREAM_ALL);

    // Variant 2 sums the whole local buffers (with halos), so the halos must be zero and stay zero:
    // the products are only written in the computational domain
    const int3 m      = acDeviceGetLocalConfig(device)[AC_mlocal];
    const size_t count = (size_t)m.x * (size_t)m.y * (size_t)m.z;
    {
        AcReal *in, *out;
        acDeviceGetVertexBufferPtrs(device, BENCH_PAP, &in, &out);
        cgbench_zero(in, count);
        cgbench_zero(out, count);
        acDeviceGetVertexBufferPtrs(device, BENCH_RZ, &in, &out);
        cgbench_zero(in, count);
        cgbench_zero(out, count);
    }

    const int warmup = env_int("CGBENCH_WARMUP", 10);
    const int steps  = env_int("CGBENCH_STEPS", 100);

    // ---- fused ----
    for (int i = 0; i < warmup; ++i) acGridExecuteTaskGraph(fused_graph, 1);
    acGridSynchronizeStream(STREAM_ALL);
    for (int i = 0; i < steps; ++i) {
        MPI_Barrier(MPI_COMM_WORLD);
        const double t0 = MPI_Wtime();
        acGridExecuteTaskGraph(fused_graph, 1);
        acGridSynchronizeStream(STREAM_ALL);
        const double t1 = MPI_Wtime();
        if (pid == 0) fprintf(stderr, "CGBENCH fused took: %.14e\n", t1 - t0);
    }
    const double fused_pAp = acDeviceGetOutput(device, BENCH_pTAp);
    const double fused_rz  = acDeviceGetOutput(device, BENCH_rTz);

    // ---- separate (kernel writes products, CUB sums them) ----
    // Find which of the two buffers holds the result after a graph execution (in/out may swap)
    acGridExecuteTaskGraph(separate_graph, 1);
    acGridSynchronizeStream(STREAM_ALL);
    bool use_in = true;
    {
        AcReal *pap_in, *pap_out, *rz_in, *rz_out;
        acDeviceGetVertexBufferPtrs(device, BENCH_PAP, &pap_in, &pap_out);
        acDeviceGetVertexBufferPtrs(device, BENCH_RZ, &rz_in, &rz_out);
        double a[2], b[2];
        cgbench_cub_sum2(pap_in, rz_in, count, a);
        cgbench_cub_sum2(pap_out, rz_out, count, b);
        MPI_Allreduce(MPI_IN_PLACE, a, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, b, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        use_in = rel_diff(a[0], fused_pAp) <= rel_diff(b[0], fused_pAp);
        if (pid == 0)
            fprintf(stderr, "CGBENCH separate buffer check: in %.14e out %.14e fused %.14e -> using %s\n", a[0], b[0],
                    fused_pAp, use_in ? "in" : "out");
    }
    double separate_res[2] = {0, 0};
    auto separate_step = [&](double* kernel_time, double* cub_time) {
        const double t0 = MPI_Wtime();
        acGridExecuteTaskGraph(separate_graph, 1);
        acGridSynchronizeStream(STREAM_ALL);
        const double t1 = MPI_Wtime();
        AcReal *pap_in, *pap_out, *rz_in, *rz_out;
        acDeviceGetVertexBufferPtrs(device, BENCH_PAP, &pap_in, &pap_out);
        acDeviceGetVertexBufferPtrs(device, BENCH_RZ, &rz_in, &rz_out);
        cgbench_cub_sum2(use_in ? pap_in : pap_out, use_in ? rz_in : rz_out, count, separate_res);
        MPI_Allreduce(MPI_IN_PLACE, separate_res, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        const double t2 = MPI_Wtime();
        if (kernel_time) *kernel_time = t1 - t0;
        if (cub_time) *cub_time = t2 - t1;
    };
    for (int i = 0; i < warmup; ++i) separate_step(NULL, NULL);
    for (int i = 0; i < steps; ++i) {
        MPI_Barrier(MPI_COMM_WORLD);
        double tk, tc;
        separate_step(&tk, &tc);
        if (pid == 0) fprintf(stderr, "CGBENCH separate took: %.14e kernel %.14e cub %.14e\n", tk + tc, tk, tc);
    }

    // ---- two DSL kernels ----
    for (int i = 0; i < warmup; ++i) acGridExecuteTaskGraph(two_dsl_graph, 1);
    acGridSynchronizeStream(STREAM_ALL);
    for (int i = 0; i < steps; ++i) {
        MPI_Barrier(MPI_COMM_WORLD);
        const double t0 = MPI_Wtime();
        acGridExecuteTaskGraph(two_dsl_graph, 1);
        acGridSynchronizeStream(STREAM_ALL);
        const double t1 = MPI_Wtime();
        if (pid == 0) fprintf(stderr, "CGBENCH two_dsl took: %.14e\n", t1 - t0);
    }
    const double two_pAp = acDeviceGetOutput(device, BENCH3_pTAp);
    const double two_rz  = acDeviceGetOutput(device, BENCH3_rTz);

    if (pid == 0) {
        fprintf(stderr, "CGBENCH values pTAp: fused %.14e separate %.14e two_dsl %.14e\n", fused_pAp, separate_res[0],
                two_pAp);
        fprintf(stderr, "CGBENCH values rTz:  fused %.14e separate %.14e two_dsl %.14e\n", fused_rz, separate_res[1],
                two_rz);
        fprintf(stderr, "CGBENCH max rel diff vs fused: separate %.3e two_dsl %.3e\n",
                fmax(rel_diff(separate_res[0], fused_pAp), rel_diff(separate_res[1], fused_rz)),
                fmax(rel_diff(two_pAp, fused_pAp), rel_diff(two_rz, fused_rz)));
        fprintf(stderr, "CGBENCH grid %d %d %d, procs %d, STENCIL_ORDER %d, local m %d %d %d\n", info[AC_ngrid].x,
                info[AC_ngrid].y, info[AC_ngrid].z, nprocs, (int)STENCIL_ORDER, m.x, m.y, m.z);
    }

    cgbench_free();
    acGridQuit();
    ac_MPI_Finalize();
    fflush(stdout);
    finalized = true;
    if (pid == 0) fprintf(stderr, "CG_BENCH complete\n");
    return EXIT_SUCCESS;
}

#else
int
main(void)
{
    printf("The library was built without MPI support. Rebuild Astaroth with cmake -DMPI_ENABLED=ON.\n");
    return EXIT_FAILURE;
}
#endif
