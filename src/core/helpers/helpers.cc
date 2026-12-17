#include "astaroth_helpers.h"

#include <fenv.h>
#include <signal.h>

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/resource.h>

#include <cfloat>

#include "ac_helpers.h"
#include "ac_mpi.h"
#include "acreal.h"
#include "astaroth_cuda_wrappers.h"
#include "astaroth_device_headers.h"
#include "config_helpers.h"
#include "errchk.h"
#include "host_datatypes.h"

#ifndef __APPLE__
static int original_excepts{};
#endif

static sigset_t original_signal_bits{};

void
ac_unset_floating_point_exceptions()
{
#ifdef __APPLE__
#else
        original_excepts = fegetexcept();
        fedisableexcept(FE_ALL_EXCEPT);
#endif
}

void
ac_unset_env()
{
    ac_restore_floating_point_exceptions();
    sigset_t unblock;
    sigemptyset(&unblock);
    sigaddset(&unblock, SIGCHLD);
    pthread_sigmask(SIG_UNBLOCK, &unblock, &original_signal_bits);
}

void
ac_restore_floating_point_exceptions()
{
#ifdef __APPLE__
#else
        feenableexcept(original_excepts);
#endif
}

void
ac_restore_env(const sigset_t old)
{
    ac_restore_floating_point_exceptions();
    pthread_sigmask(SIG_SETMASK, &original_signal_bits, NULL);
}

const char*
acLibraryVersion(const char* library, const int counter, const AcCommunicator* comm)
{
	if(counter == 0) return library;
	const size_t new_library_len = 40000;
	static char new_library[new_library_len];
	snprintf(new_library,new_library_len,"%s_v%d",library,counter);
	int pid = 0;
#if AC_MPI_ENABLED
	ERRCHK_ALWAYS(comm != NULL && comm->handle != MPI_COMM_NULL);
	MPI_Comm_rank(comm->handle,&pid);
#else
	(void)comm;
#endif
	if(pid == 0)
	{
		const size_t cmd_len = 60000;
		char cmd[cmd_len];
		snprintf(cmd,cmd_len,"cp %s %s",library,new_library);
		int ret = system(cmd);
		if(ret != 0)
		{
			fprintf(stderr,"Was not able to generate new version number of library: %s!\n",new_library);
		}
	}
#if AC_MPI_ENABLED
	MPI_Barrier(comm->handle);
#endif
	return new_library;
}

size_t
acGetSizeFromDim(const int dim, const Volume dims)
{
    	const auto size   = dim == X_ORDER_INT ? dims.x :
        		    dim == Y_ORDER_INT ? dims.y :
        		    dims.z;
        return size;
}

Volume
acGetVolumeFromShape(const AcShape shape)
{
	return {shape.x,shape.y,shape.z};
}


int acMemUsage()
{
	struct rusage usage;
	int res=getrusage(RUSAGE_SELF,&usage);
	ERRCHK_ALWAYS(res == 0);

	return usage.ru_maxrss;
}

size_t
acGetAmountOfDeviceMemoryFree()
{
	size_t free_mem, total_mem;
	ERRCHK_CUDA_ALWAYS(acMemGetInfo(&free_mem,&total_mem));
	return free_mem;
}

int3
ceil(AcReal3 a)
{
	return (int3){(int)ceil(a.x), (int)ceil(a.y), (int)ceil(a.z)};
}

size3_t
ceil_div(const size3_t& a, const int3& b)
{
	const int3 factors = ceil((AcReal3){(AcReal)a.x/(AcReal)b.x, (AcReal)a.y/(AcReal)b.y, (AcReal)a.z/(AcReal)b.z});
	return (size3_t){(unsigned int)factors.x,(unsigned int)factors.y,(unsigned int)factors.z};
}

size3_t
ceil_div(const size3_t& a, const size3_t& b)
{
	const int3 factors = ceil((AcReal3){(AcReal)a.x/(AcReal)b.x, (AcReal)a.y/(AcReal)b.y, (AcReal)a.z/(AcReal)b.z});
	return (size3_t){(unsigned int)factors.x,(unsigned int)factors.y,(unsigned int)factors.z};
}
int3
ceil_div(const int3& a, const int3& b)
{
	const int3 factors = ceil((AcReal3){(AcReal)a.x/(AcReal)b.x, (AcReal)a.y/(AcReal)b.y, (AcReal)a.z/(AcReal)b.z});
	return (int3){factors.x,factors.y,factors.z};
}

size_t
ceil_div(const size_t& a, const size_t& b)
{
	return (size_t)ceil((AcReal)(1. * a) / b);
}

size3_t
ceil_div(const size3_t& a, const int& b)
{
	return ceil_div(a,(int3){b,b,b});
}

cudaDeviceProp
get_device_prop()
{
  cudaDeviceProp props;
  (void)acGetDeviceProperties(&props, 0);
  return props;
}

Volume
get_bpg(Volume dims, const Volume tpb)
{
  //TP: but dependency on implementation on comment for now
  //    since not used and enables this to be compiled in helpers
  /**
  switch (IMPLEMENTATION) {
  case IMPLICIT_CACHING:             // Fallthrough
  case EXPLICIT_CACHING:             // Fallthrough
  case EXPLICIT_CACHING_3D_BLOCKING: // Fallthrough
  case EXPLICIT_CACHING_4D_BLOCKING: // Fallthrough
  case EXPLICIT_PINGPONG_txw:        // Fallthrough
  case EXPLICIT_PINGPONG_txy:        // Fallthrough
  case EXPLICIT_PINGPONG_txyblocked: // Fallthrough
  case EXPLICIT_PINGPONG_txyz:       // Fallthrough
  case EXPLICIT_ROLLING_PINGPONG: {
  **/
  return (Volume){
      as_size_t(ceil_div(dims.x,tpb.x)),
      as_size_t(ceil_div(dims.y,tpb.y)),
      as_size_t(ceil_div(dims.z,tpb.z)),
  };
  /**
  }
  default: {
    ERROR("Invalid IMPLEMENTATION in get_bpg");
    return (Volume){0, 0, 0};
  }
  **/
}

AcMeshOrder
acGetMeshOrderForProfile(const AcProfileType type)
{
    	switch(type)
    	{
    	        case(PROFILE_X):
    	    	    return ZYX;
    	        case(PROFILE_Y):
		    return XZY;
    	        case(PROFILE_Z):
			return XYZ;
    	        case(PROFILE_XY):
			return ZXY;
    	        case(PROFILE_XZ):
			return YXZ;
    	        case(PROFILE_YX):
			return ZYX;
    	        case(PROFILE_YZ):
			return XYZ;
    	        case(PROFILE_ZX):
			return YZX;
    	        case(PROFILE_ZY):
			return XZY;
		case(PROFILE_NONE):
			return XYZ;
    	}
	return XYZ;
};

size_t
acShapeSize(const AcShape shape)
{
  return shape.x * shape.y * shape.z * shape.w;
}

size_t
acShapeCount(const AcShape shape)
{
	return shape.x*shape.y*shape.z*shape.w;
}


void
acQueryIntparams(void)
{
    for (int i = 0; i < NUM_INT_PARAMS; ++i)
        printf("%s (%d)\n", intparam_names[i], i);
}

void
acQueryInt3params(void)
{
    for (int i = 0; i < NUM_INT3_PARAMS; ++i)
        printf("%s (%d)\n", int3param_names[i], i);
}

void
acQueryRealparams(void)
{
    for (int i = 0; i < NUM_REAL_PARAMS; ++i)
        printf("%s (%d)\n", realparam_names[i], i);
}

void
acQueryReal3params(void)
{
    for (int i = 0; i < NUM_REAL3_PARAMS; ++i)
        printf("%s (%d)\n", real3param_names[i], i);
}


void
acQueryKernels(void)
{
    for (int i = 0; i < NUM_KERNELS; ++i)
        printf("%s (%d)\n", kernel_names[i], i);
}

void
acStoreConfig(const AcMeshInfo info, const char* filename)
{
	if(!ac_mpi_root(info)) return;
        ac_unset_floating_point_exceptions();
	FILE* fp =  filename == NULL ? stdout : fopen(filename,"w");
	AcScalarTypes::run<load_scalars>(info, fp, "", false);
	AcArrayTypes::run<load_arrays>(info,fp, "", false);

	AcScalarCompTypes::run<load_comp_scalars>(info.run_consts, fp, "", false);
	AcArrayCompTypes::run<load_comp_arrays>(info,    fp, "", false);
	if(filename != NULL) fclose(fp);
        ac_restore_floating_point_exceptions();
}

void
acStoreRunConsts(const AcMeshInfo info, const char* filename)
{
	FILE* fp = fopen(filename,"w");
	AcScalarCompTypes::run<load_comp_scalars>(info.run_consts, fp,"override const", true);
	AcArrayCompTypes::run<load_comp_arrays>(info, fp,"override const", true);
	fclose(fp);
}

static
AcReal*
acCallocHostReal(const size_t n_cells)
{
    AcReal* res;
    const size_t bytes = sizeof(AcReal)*n_cells;
    ERRCHK_CUDA_ALWAYS(acMallocHost((void**)&res, bytes));
    ERRCHK_ALWAYS(res);
    memset(res,0,bytes);
    return res;
}

AcReal*
acHostCreateVertexBufferVariable(const AcMeshInfo info, const VertexBufferHandle vtxbuf)
{
    const size_t n_cells = acVertexBufferSize(info,vtxbuf);
    return acCallocHostReal(n_cells);
}

AcReal*
acHostCreateVertexBuffer(const AcMeshInfo info)
{
    const size_t n_cells = acVertexBufferSize(info);
    return acCallocHostReal(n_cells);
}

AcResult
acHostMeshCreateProfiles(AcMesh* mesh)
{
    const auto mm = acGetLocalMM(mesh->info);
    const size3_t counts = (size3_t){as_size_t(mm.x),as_size_t(mm.y),as_size_t(mm.z)};
    for(int p = 0; p < NUM_PROFILES; ++p)
    {
	    mesh->profile[p] = acCallocHostReal(prof_count(Profile(p),counts));
            ERRCHK_ALWAYS(mesh->profile[p]);
    }
    return AC_SUCCESS;
}

AcResult
acHostMeshCreate(const AcMeshInfo info, AcMesh* mesh)
{
    mesh->info = info;
    acHostUpdateParams(&mesh->info);
    for (size_t w = 0; w < NUM_VTXBUF_HANDLES; ++w) 
	mesh->vertex_buffer[w] = acHostCreateVertexBuffer(mesh->info,VertexBufferHandle(w));
    return acHostMeshCreateProfiles(mesh);
}

AcResult
acHostMeshCopyVertexBuffers(const AcMesh src, AcMesh dst)
{
    for (size_t w = 0; w < NUM_VTXBUF_HANDLES; ++w) {
        if(src.vertex_buffer[w] == NULL) continue;
	if(dst.vertex_buffer[w] == NULL) continue;
	memcpy(dst.vertex_buffer[w], src.vertex_buffer[w], acVertexBufferSizeBytes(src.info,VertexBufferHandle(w)));
    }
    return AC_SUCCESS;
}

AcResult
acHostMeshCopy(const AcMesh src, AcMesh* dst)
{
    ERRCHK_ALWAYS(acHostMeshCreate(src.info,dst) == AC_SUCCESS);
    ERRCHK_ALWAYS(acHostMeshCopyVertexBuffers(src,*dst) == AC_SUCCESS);
    return AC_SUCCESS;
}

AcResult
acHostGridMeshCreate(const AcMeshInfo info, AcMesh* mesh)
{
    mesh->info = info;
    const size_t n_cells = acGridVertexBufferSize(mesh->info);
    for (size_t w = 0; w < NUM_VTXBUF_HANDLES; ++w) {
        mesh->vertex_buffer[w] = acCallocHostReal(n_cells);
        ERRCHK_ALWAYS(mesh->vertex_buffer[w]);
    }

    return AC_SUCCESS;
}

AcReal
get_reduce_state_flush_var_real(const AcReduceOp state)
{
	return 
		(state == AC_REDUCE_OP_NO_REDUCE || state == AC_REDUCE_OP_SUM) ? (AcReal)0.0 :
		(state == AC_REDUCE_OP_MIN) ? AC_REAL_MAX :
		(state == AC_REDUCE_OP_MAX) ? -AC_REAL_MAX :
		(AcReal)0.0;
}

int
get_reduce_state_flush_var_int(const AcReduceOp state)
{
	return 
		(state == AC_REDUCE_OP_NO_REDUCE || state == AC_REDUCE_OP_SUM) ? 0 :
		(state == AC_REDUCE_OP_MIN) ? INT_MAX:
		(state == AC_REDUCE_OP_MAX) ? -INT_MAX:
		0;
}

#if AC_DOUBLE_PRECISION
float
get_reduce_state_flush_var_float(const AcReduceOp state)
{
	return 
		(state == AC_REDUCE_OP_NO_REDUCE || state == AC_REDUCE_OP_SUM) ? (float)0.0 :
		(state == AC_REDUCE_OP_MIN) ? FLT_MAX :
		(state == AC_REDUCE_OP_MAX) ? -FLT_MAX :
		(float)0.0;
}
#endif

#include <random>
static std::mt19937 rng{};

AcResult
acSrand(size_t seed)
{
	rng.seed(seed);
	return AC_SUCCESS;
}

AcReal
acRand()
{
	//rng returns an int from [0,2^32-1] so dividing by 2^32 gives a real in [0,1)
	return static_cast<AcReal>(rng()) / AcReal(4294967296.0);
}

int
acRandInt(const int min, const int max)
{
    const uint32_t r = rng();
    const uint32_t range =
        static_cast<uint32_t>(max - min) + 1;
    return min + static_cast<int>(r % range);
}
