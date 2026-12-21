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
    Running: mpirun -np <num processes> <executable>
*/
#include "astaroth.h"
#include "astaroth_utils.h"
#include "errchk.h"
#include "user_constants.h"

#if AC_MPI_ENABLED

#include <mpi.h>
#include <vector>



#include <stdlib.h>
double
drand()
{
	return (double)(rand()) / (double)(rand());
}


int
main(void)
{
    int nprocs, pid;
    MPI_Init(NULL,NULL);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
    MPI_Comm_rank(MPI_COMM_WORLD, &pid);

    // Set random seed for reproducibility
    srand(321654987);

    // CPU alloc
    AcMeshInfo info;
    acLoadConfig("tfm.conf", &info);

    acPushToConfig(info,AC_MPI_comm_strategy,AC_MPI_COMM_STRATEGY_DUP_WORLD);
    acPushToConfig(info,AC_proc_mapping_strategy,AC_PROC_MAPPING_STRATEGY_MORTON);
    acPushToConfig(info,AC_decompose_strategy,AC_DECOMPOSE_STRATEGY_MORTON);
    const int3 decomp = acDecompose(nprocs,info);
    const int3 pid_3d = acGetPid3D(pid,decomp,info);

    acSetLocalMeshDims(
		    info[AC_ngrid].x/decomp.x,
		    info[AC_ngrid].y/decomp.y,
		    info[AC_ngrid].z/decomp.z,
		    &info);
    acHostUpdateParams(&info);
    info.comm->handle = MPI_COMM_WORLD;

    const int max_devices = 8;
    if (nprocs > max_devices) {
        fprintf(stderr,
                "Cannot run autotest, nprocs (%d) > max_devices (%d) this test works only with a single device\n",
                nprocs, max_devices);
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        return EXIT_FAILURE;
    }

    #if AC_RUNTIME_COMPILATION
    const char* build_str = "-DBUILD_SAMPLES=OFF -DBUILD_STANDALONE=OFF -DBUILD_SHARED_LIBS=ON -DMPI_ENABLED=ON -DOPTIMIZE_MEM_ACCESSES=ON -DOPTIMIZE_INPUT_PARAMS=ON -DBUILD_ACM=OFF";
    acCompile(build_str,info);
    acLoadLibrary(info);
    acLoadUtils(info);
    #endif

    acGridInit(info);

    AcMesh model, candidate;
    acHostMeshCreate(info, &model);
    acHostMeshRandomize(&model);
    acHostMeshRandomize(&model);
    acDeviceLoadMesh(acGridGetDevice(), STREAM_DEFAULT, model);
    acDeviceSynchronizeStream(acGridGetDevice(), STREAM_DEFAULT);

    const auto graph = acGetOptimizedDSLTaskGraph(AC_tfm_update);
    acGridExecuteTaskGraph(graph,1);
    //IK: optional correctness dump: all profiles of this rank after the first step, to compare
    //    against a reference run (TFM_DUMP=<prefix>)
    if(const char* dump = getenv("TFM_DUMP"))
    {
      acGridSynchronizeStream(STREAM_ALL);
      char path[4096];
      snprintf(path,sizeof(path),"%s.rank%d.bin",dump,pid);
      FILE* fp = fopen(path,"wb");
      ERRCHK_ALWAYS(fp);
      const auto mlocal = as_size_t(acDeviceGetLocalConfig(acGridGetDevice())[AC_mlocal]);
      for(int p = 0; p < NUM_PROFILES; ++p)
      {
        const size_t count = prof_count((Profile)p,mlocal);
        std::vector<AcReal> buf(count);
        AcMesh tmp{};
        tmp.profile[p] = buf.data();
        acDeviceStoreProfile(acGridGetDevice(),(Profile)p,&tmp);
        fwrite(buf.data(),sizeof(AcReal),count,fp);
      }
      fclose(fp);
    }
    for(int i = 0; i < 10; ++i) acGridExecuteTaskGraph(graph,1);
    for(int i = 0; i < 100; ++i)
    {
      const AcReal start_time = MPI_Wtime();
      acGridExecuteTaskGraph(graph,1);
      acGridSynchronizeStream(STREAM_ALL);
      const AcReal end_time   = MPI_Wtime();
      fprintf(stderr,"TFM step took: %.14e\n",end_time-start_time);
    }
    const Volume nn = acGetLocalNN(acDeviceGetLocalConfig(acGridGetDevice()));
    AcReal full_size    = (AcReal)nn.x*nn.y*nn.z*sizeof(AcReal);
    const size_t prof   = PROF_SCRATCHPAD_INDEX(PROFILE_ucrossb11mean_x);
    AcReal reduced_size = (AcReal)acGetRealScratchpadSize(prof);
    printf("Saving a factor of %14e memory for profile scratchpads\n",
       full_size/reduced_size);
    const int retval = AC_SUCCESS;
    acGridSynchronizeStream(STREAM_ALL);
    if (pid == 0)
        fprintf(stderr, "TFM_TEST complete: %s\n",
                retval == AC_SUCCESS ? "No errors found" : "One or more errors found");

    acGridQuit();
    MPI_Finalize();
    return retval == AC_SUCCESS ? EXIT_SUCCESS : EXIT_FAILURE;
}

#else
int
main(void)
{
    printf("The library was built without MPI support, cannot run mpitest. Rebuild Astaroth with "
           "cmake -DMPI_ENABLED=ON .. to enable.\n");
    return EXIT_FAILURE;
}
#endif // AC_MPI_ENABLES
