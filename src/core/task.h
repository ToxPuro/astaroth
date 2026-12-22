/*
    Copyright (C) 2020-2026, Oskar Lappi, Touko Puro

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
#pragma once
#include <mpi.h>

#include <array>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "astaroth_grid.h"
#include "decomposition/decomposition.h"  //getPid and friends
#include "kernels/kernels.h"              //AcRealPacked, VertexBufferArray
#include "math_utils.h"                   //max. Also included in decomposition.h
#include "timer_hires.h"


#define SWAP_CHAIN_LENGTH (2) // Swap chain lengths other than two not supported
static_assert(SWAP_CHAIN_LENGTH == 2);

//TP: TODO: move somewhere more appropriate
typedef struct {
    AcKernel kernel_enum;
    cudaStream_t stream;
    int step_number;
    Volume start;
    Volume end;
    #if AC_MPI_ENABLED
    LoadKernelParamsFunc* load_func;
    #endif
} KernelParameters;

struct TraceFile;

/**
 * Regions
 * -------
 *
 * Regions are identified by a non-zero region id of type {-1,0,1}^3
 * A region's id describes its position the region topology of the subdomain.
 *
 * There are three families of regions: Exchange_output message regions, outgoing
 * message regions, and compute regions. The three families each cover some
 * zone of data, as follows:
 *  - Compute_output: entire inner domain
 *  - Compute_input: the entire extended domain (including the halo)
 *  - Exchange_input: the shell of the inner domain
 *  - Exchange_output: the halo
 * The names of the families have been chosen to represent the constituent
 * regions' purpose in the context of tasks that use them.
 *
 * A triplet in {-1,0,1}^3 identifies each specific region in a family.
 * There is a mapping between integers in {0,...,27} and the identifiers.
 * The integer form is e.g. used as part of the tag used to identify a region
 * in an MPI message.
 */

enum class RegionFamily { Exchange_output, Exchange_input, Compute_output, Compute_input, None };

typedef struct
{
	std::vector<Field> fields;
	std::vector<Profile> profiles;
	std::vector<KernelReduceOutput> reduce_outputs;
} RegionMemory;

typedef struct
{
	std::vector<Field> fields;
	const Profile* profiles;
	const size_t   num_profiles;
	const KernelReduceOutput* reduce_outputs;
	const size_t  num_reduce_outputs;
} RegionMemoryInputParams;

struct Region {
    Volume position;
    Volume dims;
    Volume comp_dims;
    Volume halo;
    size_t volume;

    RegionFamily family;
    int3 id;
    int tag;

    RegionMemory memory;

    // facet class 0 = inner core
    // facet class 1 = face
    // facet class 2 = edge
    // facet class 3 = corner
    size_t facet_class;

    static constexpr int min_halo_tag   = 1;
    static constexpr int max_halo_tag   = 27;
    static constexpr int n_halo_regions = max_halo_tag - min_halo_tag + 1;
    static constexpr int min_comp_tag   = 0;
    static constexpr int max_comp_tag   = 27;
    static constexpr int n_comp_regions = max_comp_tag - min_comp_tag + 1;

    static int id_to_tag(int3 id);
    static int3 tag_to_id(int tag);
    static int tag_to_facet_class(int tag);

    static AcBoundary boundary(uint3_64 decomp, int pid, int tag, AcProcMappingStrategy proc_mapping_strategy);
    static AcBoundary boundary(uint3_64 decomp, int3 pid3d, int3 id);
    static bool is_on_boundary(uint3_64 decomp, int pid, int tag, AcBoundary boundary, AcProcMappingStrategy proc_mapping_strategy);
    static bool is_on_boundary(uint3_64 decomp, int3 pid3d, int3 id, AcBoundary boundary);

    Region(RegionFamily family_, int tag_, const AcBoundary depends_on_boundary, const AcBoundary computes_on_boundary, Volume position_, Volume dims_, const Volume ghosts, const RegionMemoryInputParams, const int max_comp_facet_class, const AcRedBlackState red_black_state);
    Region(RegionFamily family_, int3 id_, Volume position_, Volume nn, Volume halos_, const RegionMemoryInputParams);
    Region(Volume position_, Volume dims_, int tag_, const RegionMemory mem_);
    Region(Volume position_, Volume dims_, Volume comp_dims_, Volume halos_, int tag_, const RegionMemory mem_, RegionFamily family_);

    Region translate(int3 translation);
    bool overlaps(const Region* other) const;
    AcBool3 geometry_overlaps(const Region* other) const;
    bool fields_overlap(const Region* other) const;
    AcBoundary boundary(uint3_64 decomp, int pid, AcProcMappingStrategy proc_mapping_strategy);
    bool is_on_boundary(uint3_64 decomp, int pid, AcBoundary boundary, AcProcMappingStrategy proc_mapping_strategy);
};

/**
 * Task interface
 * --------------
 *
 * Each task is tied to an output region (and input regions, but they are not explicit members of
 * Task). Tasks may depend on other Tasks. The existence of dependency between two tasks is deduced
 * from their input and output regions. At the moment, this is done explicitly by comparing region
 * ids and happens in grid.cc:GridInit()
 */
// Reduction phase timer, enabled with AC_time_reduction_phases
typedef struct AcPhaseTimer {
    cudaEvent_t start_event{};
    cudaEvent_t stop_event{};
    bool checked = false;
    bool on      = false;
    bool pending = false;
    double wall  = 0;
    bool enabled();
    void start(const cudaStream_t stream);
    void stop(const cudaStream_t stream);
    void collect(const std::string& key);
    void wall_start();
    void wall_stop(const std::string& key);
} AcPhaseTimer;

void acPrintReductionPhaseTimes();

typedef class Task {
  protected:
    Device device;
    cudaStream_t stream;
    VertexBufferArray vba;
    std::array<bool, NUM_VTXBUF_HANDLES+NUM_PROFILES> swap_offset;

    int state;

  public:
    std::vector<std::pair<std::weak_ptr<Task>, size_t>> dependents;
    struct {
        std::vector<size_t> counts;
        std::vector<size_t> targets;
    } dep_cntr;

    struct {
        size_t i;
        size_t end;
    } loop_cntr;

    int rank;  // MPI rank
    int order; // the ordinal position of the task in a serial execution (within its region)
    bool active;
    std::string name;
    AcTaskType task_type;
    AcBoundary boundary; // non-zero if a boundary condition task, indicating which boundary

    std::vector<Region> input_regions;
    Region output_region;
    Region launch_region;
    std::vector<Region> output_parts; // if set, the exact written regions (output_region is their bounding box)

    std::vector<AcRealParam> input_parameters;

    static const int wait_state = 0;


  protected:
    bool poll_stream();

  public:
    Task(int order_, std::vector<Region> input_regions_, Region output_region, AcTaskDefinition op,
         Device device_, std::array<bool, NUM_VTXBUF_HANDLES+NUM_PROFILES> swap_offset_);
    virtual ~Task() {};

    virtual bool test()                               = 0;
    virtual void advance(const TraceFile* trace_file) = 0;

    void registerDependent(std::shared_ptr<Task> t, size_t offset);
    void registerPrerequisite(size_t offset);
    bool isPrerequisiteTo(std::shared_ptr<Task> other);

    void setIterationParams(size_t begin, size_t end);
    void update(std::array<bool, NUM_VTXBUF_HANDLES+NUM_PROFILES> vtxbuf_swaps, const TraceFile* trace_file);
    bool isFinished();

    void notifyDependents();
    void satisfyDependency(size_t iteration);

    void syncVBA();
    void swapVBA(std::array<bool, NUM_VTXBUF_HANDLES+NUM_PROFILES> vtxbuf_swaps);

    void logStateChangedEvent(const char* from, const char* to);
    virtual bool isComputeTask();
    virtual bool isHaloExchangeTask();
    bool swaps_overlap(const Task* other);
} Task;

// Compute tasks
enum class ComputeState { Waiting = Task::wait_state, Running };

typedef class ComputeTask : public Task {
  private:
    // ComputeKernel compute_func;
    KernelParameters params;

  public:
    ComputeTask(AcTaskDefinition op, int order_, int region_tag, Volume start, Volume dims, Device device_,
                std::array<bool, NUM_VTXBUF_HANDLES+NUM_PROFILES> swap_offset_,
	        const std::array<int,NUM_FIELDS>& fields_already_depend_on_boundaries, const int max_facet_class
		);
    ComputeTask(AcTaskDefinition op, int order_, Region input_region, Region output_region, Device device_,std::array<bool, NUM_VTXBUF_HANDLES+NUM_PROFILES> swap_offset_,
	        	std::array<int,NUM_FIELDS>& fields_already_depend_on_boundaries
		    );
    ComputeTask(AcTaskDefinition op, int order_, std::vector<Region> input_regions, Region output_region, Device device_,std::array<bool, NUM_VTXBUF_HANDLES+NUM_PROFILES> swap_offset_,
	        	std::array<int,NUM_FIELDS>& fields_already_depend_on_boundaries
		    );

    ~ComputeTask();
    ComputeTask(const ComputeTask& other)            = delete;
    ComputeTask& operator=(const ComputeTask& other) = delete;
    void compute();
    AcPhaseTimer timer;
    void advance(const TraceFile* trace_file);
    bool test();
    bool isComputeTask();
    AcKernel getKernel();

    static std::shared_ptr<ComputeTask>
    RayUpdate(AcTaskDefinition op, int order_, const int3 boundary_id,const int3 ray_direction, Device device_,std::array<bool, NUM_VTXBUF_HANDLES+NUM_PROFILES> swap_offset_,
	        std::array<int,NUM_FIELDS>& fields_already_depend_on_boundaries);
} ComputeTask;

// Resources shared by all task graphs
//TP: task graphs are never executed concurrently, so the CUDA streams and message buffers
//    allocated for one task graph are reused by all later task graphs.
//    Within a single task graph each task still gets its own stream and each message its own buffer.
struct HaloMessage;
//TP: the memory of a pooled buffer is never freed or reallocated before taskgraph_resources_release():
//    with CUDA-aware MPI the neighbors can have the buffer mapped (e.g. through cached IPC handles),
//    and freeing it while a run is going on could leave them pointing to freed memory.
typedef struct PooledBuffer {
    char* data        = NULL;
    char* data_pinned = NULL; // allocated with the same size as data, only if the buffer was requested pinned
    size_t bytes      = 0;
    // The last message that used the buffer: its MPI requests (e.g. unfinished sends) have to complete before the buffer is reused
    HaloMessage* user = NULL;
} PooledBuffer;

// Call around the construction of the tasks of a task graph
void taskgraph_resources_begin_graph();
void taskgraph_resources_end_graph();
// Frees all pooled streams and buffers
void taskgraph_resources_release();

// Communication
enum class HaloMessageType { Send, Receive};
typedef struct HaloMessage {
    HaloMessageType type;
    int real_length;
    int single_length;
    int half_length;
    AcRealPacked* real_data;
    float* single_data;
    __half* half_data;
    char* all_data;
    size_t real_bytes;
    size_t single_bytes;
    size_t half_bytes;
    size_t all_bytes;
    size_t all_bytes_per_process;
    AcRealPacked* real_data_pinned;
    float*        single_data_pinned;
    __half*       half_data_pinned;
    char*         all_data_pinned;
    bool pinned = false; // Set if data was received to pinned memory
    std::vector<MPI_Request> requests;
    int tag;
    int non_namespaced_tag;
    std::vector<int> counterpart_ranks;
    PooledBuffer* buffer = NULL;

    HaloMessage(size_t size, size_t single_length_, size_t half_length_, const int tag0, const int tag, const std::vector<int> counterpart_ranks, const HaloMessageType type);
    ~HaloMessage();
    void bind();
    void pin(const Device device, const cudaStream_t stream);
    void unpin(const Device device, const cudaStream_t stream);
} HaloMessage;


typedef struct HaloMessageSwapChain {
    int buf_idx;
    std::vector<HaloMessage> buffers;

    HaloMessageSwapChain();
    HaloMessageSwapChain(size_t size,size_t single_length_, size_t half_length_, const int tag0, const int tag, const std::vector<int> counterpart_ranks, const HaloMessageType type);
    HaloMessageSwapChain(Volume dims, size_t nvars, size_t  single_nvars, size_t half_nvars, const int tag0, const int tag, const std::vector<int> counterpart_ranks, const HaloMessageType type);
    void update_counterpart_ranks(const std::vector<int> counterpart_ranks);

    HaloMessage* get_current_buffer();
    HaloMessage* get_fresh_buffer();
} HaloMessageSwapChain;

enum class HaloExchangeState { Waiting = Task::wait_state, Packing, Exchanging, Unpacking, Moving };

class HaloExchangeBatchTask;
typedef class HaloExchangeTask : public Task {
    friend class HaloExchangeBatchTask;
  private:
    bool sending;
    bool receiving;
    bool shear_periodic;
    bool pole_periodic; //y halo across a pole, see AC_pole_periodic_y
    AcRedBlackState red_black;
    AcPrecision comm_precision; //see AC_halo_exchange_precision, has to be declared before the buffers
    HaloMessageSwapChain recv_buffers;
    HaloMessageSwapChain send_buffers;
  public:
    HaloExchangeTask(AcTaskDefinition op, int order_, const Volume start, const Volume dims, int tag_0, int halo_region_tag, AcGridInfo grid_info,
                     Device device_,
                     std::array<bool, NUM_VTXBUF_HANDLES+NUM_PROFILES> swap_offset_, const bool shear_periodic_,
                     const bool pole_periodic_ = false);
    ~HaloExchangeTask();
    HaloExchangeTask(const HaloExchangeTask& other)            = delete;
    HaloExchangeTask& operator=(const HaloExchangeTask& other) = delete;

    void sync();
    void wait_send();
    void wait_recv();

    void pack();
    void unpack();

    void move();

    void send();
    void receive();
    void exchange();

    void sendDevice();
    void receiveDevice();
    void exchangeDevice();
    bool sendingToItself();

    void sendHost();
    void receiveHost();
    void exchangeHost();

    void advance(const TraceFile* trace_file);
    bool test();
    bool isHaloExchangeTask();
} HaloExchangeTask;

enum class HaloMoveBatchState { Waiting = Task::wait_state, Moving };

typedef class HaloMoveBatchTask : public Task {
  private:
    std::vector<VertexBufferHandle> fields;
    AcMoveSegment* d_segments = NULL;
    int num_segments          = 0;
    int total                 = 0;
  public:
    HaloMoveBatchTask(AcTaskDefinition op, int order_, const std::vector<std::shared_ptr<HaloExchangeTask>>& tasks,
                      Device device_, std::array<bool, NUM_VTXBUF_HANDLES+NUM_PROFILES> swap_offset_);
    ~HaloMoveBatchTask();
    HaloMoveBatchTask(const HaloMoveBatchTask& other)            = delete;
    HaloMoveBatchTask& operator=(const HaloMoveBatchTask& other) = delete;

    void advance(const TraceFile* trace_file);
    bool test();
} HaloMoveBatchTask;

enum class HaloExchangeBatchState { Waiting = Task::wait_state, Packing, Exchanging, Unpacking };

typedef class HaloExchangeBatchTask : public Task {
  private:
    std::vector<std::shared_ptr<HaloExchangeTask>> tasks;
    std::vector<VertexBufferHandle> fields;
    int total = 0;
    AcPackSegments segments(const bool unpack);
  public:
    HaloExchangeBatchTask(AcTaskDefinition op, int order_, const std::vector<std::shared_ptr<HaloExchangeTask>>& tasks_,
                          Device device_, std::array<bool, NUM_VTXBUF_HANDLES+NUM_PROFILES> swap_offset_);
    HaloExchangeBatchTask(const HaloExchangeBatchTask& other)            = delete;
    HaloExchangeBatchTask& operator=(const HaloExchangeBatchTask& other) = delete;

    static bool can_batch(const std::vector<std::shared_ptr<HaloExchangeTask>>& tasks);
    void advance(const TraceFile* trace_file);
    bool test();
} HaloExchangeBatchTask;

enum class MPIScanTaskState { Waiting = Task::wait_state, Packing, Communicating, Unpacking };

typedef class MPIScanTask : public Task {
  private:
    HaloMessageSwapChain reduce_buffers;
    MPI_Comm scan_comm;
  public:
    MPIScanTask(AcTaskDefinition op, int order_, const Volume start, const Volume dims, int tag_0, int3 halo_region_id,
                                   AcGridInfo grid_info, Device device_,
                                   std::array<bool, NUM_VTXBUF_HANDLES+NUM_PROFILES> swap_offset_);
    ~MPIScanTask();
    MPIScanTask(const MPIScanTask& other)            = delete;
    MPIScanTask& operator=(const MPIScanTask& other) = delete;

    void pack();
    void unpack();
    void communicate();
    void advance(const TraceFile* trace_file);
    bool test();
} MPIScanTask;

enum class PeriodicRayTaskState { Waiting = Task::wait_state, Packing, Communicating, Unpacking, Computing };

typedef class PeriodicRayTask : public Task {
  private:
    HaloMessageSwapChain buffers;
    MPI_Comm gather_comm;
    int nprocs;
    int3 ray_direction;
    AcKernel kernel;
  public:
    PeriodicRayTask(AcTaskDefinition op, int order_, const Volume start, const Volume dims, int tag_0, int3 halo_region_id,
                                   AcGridInfo grid_info, Device device_,
                                   std::array<bool, NUM_VTXBUF_HANDLES+NUM_PROFILES> swap_offset_);
    ~PeriodicRayTask();
    PeriodicRayTask(const PeriodicRayTask& other)            = delete;
    PeriodicRayTask& operator=(const PeriodicRayTask& other) = delete;

    void pack();
    void unpack();
    void communicate();
    void compute();
    void advance(const TraceFile* trace_file);
    bool test();
} PeriodicRayTask;



enum class BoundaryConditionState { Waiting = Task::wait_state, Running };
typedef class BoundaryConditionTask : public Task {
  private:
    KernelParameters params;
    int3 boundary_normal;
    Volume boundary_dims;
    bool fieldwise;

  public:
    BoundaryConditionTask(AcTaskDefinition op, int3 boundary_normal_, int order_,
                                    int region_tag, const Volume start, const Volume nn, Device device_,
                                    std::array<bool, NUM_VTXBUF_HANDLES+NUM_PROFILES> swap_offset_);
    void populate_boundary_region();
    void advance(const TraceFile* trace_file);
    bool test();
} BoundaryConditionTask;

enum class ReduceState { Waiting = Task::wait_state, Reducing, Transferring, Communicating, Loading };
typedef class ReduceTask : public Task {
  private:
    bool on_halos();
    int get_id();
    AcReal local_res_real[NUM_OUTPUTS]{};
    int    local_res_int[NUM_OUTPUTS]{};
#if AC_DOUBLE_PRECISION
    float  local_res_float[NUM_OUTPUTS]{};
#endif
    MPI_Request requests[NUM_OUTPUTS+NUM_PROFILES]{};
    AcSubCommunicators sub_comms[3]{};
    AcProfileType reduces_only_prof{};
    bool nothing_to_communicate{};
    AcPhaseTimer t_reduce, t_host, t_comm, t_load, t_total;
    bool reduces_profiles{};
    bool cuda_aware_mpi_for_profiles{};

    //IK: batched profile reductions: one segmented reduce, one MPI_Iallreduce per profile type
    struct BatchedProfile {
	Profile prof;
	Volume start, end;                       // bounds before transpose
	Volume transposed_start, transposed_end; // bounds after transpose
	size_t out_offset;                       // first segment in batch_d_out
	size_t count;                            // number of segments (= values communicated)
	size_t dst_offset;                       // where the values go in the profile buffer
    };
    struct BatchedGroup {
	MPI_Comm comm;
	size_t out_offset;
	size_t count;
	AcReal* dst;   // the destination of the whole group if contiguous (see contiguous_destination), else NULL
    };
    std::vector<BatchedProfile> batch_profiles{};
    std::vector<BatchedGroup>   batch_groups{};
    size_t   batch_total{};
    size_t   batch_max_count{};
    const AcReal* batch_d_in{};
    AcReal*  batch_d_out{};
    AcReal*  batch_h_out{};
    size_t*  batch_d_begin{};
    size_t*  batch_d_end{};
    AcReal*  batch_tmp{};
    size_t   batch_tmp_size{};
    size_t   batch_tmp_bytes{};
    AcProfileScatter* batch_h_desc{};
    AcProfileScatter* batch_d_desc{};
    std::vector<AcProfileScatter> batch_desc_uploaded{};
    //TP: the buffers the segment offsets were computed for, see batched_update_layout
    std::vector<AcReduceBuffer> batch_layout{};
    void batched_set_bounds(BatchedProfile& bp, const AcReduceBuffer& buf);
    void batched_update_layout();
    void batched_setup();
    void batched_reduce();
    AcReal* contiguous_destination(const BatchedGroup& group);
    void batched_communicate();
    void batched_load();

    //IK: global scalar outputs combined into one MPI_Iallreduce per (type, op)
    struct ScalarGroup {
	AcType type;
	AcReduceOp op;
	std::vector<size_t> outputs;   // indices into reduce_outputs
	size_t offset;                 // first slot in the scalar_buf of this type
    };
    std::vector<ScalarGroup> scalar_groups{};
    std::vector<AcReal> scalar_buf_real{};
    std::vector<int>    scalar_buf_int{};
#if AC_DOUBLE_PRECISION
    std::vector<float>  scalar_buf_float{};
#endif
  public:
    ReduceTask(AcTaskDefinition op, int order_, int region_tag, const Volume start, const Volume nn, Device device_,
                std::array<bool, NUM_VTXBUF_HANDLES+NUM_PROFILES> swap_offset_, const bool split_halos);
    ~ReduceTask();
    // Owns MPI communicators: copying would lead to double frees
    ReduceTask(const ReduceTask&)            = delete;
    ReduceTask& operator=(const ReduceTask&) = delete;
    void reduce();
    void communicate();
    void load_outputs();
    void advance(const TraceFile* trace_file);
    bool test();
    void transfer_to_host();
} ReduceTask;




// A TaskGraph is a graph structure of tasks that will be executed
// The tasks have dependencies, which are defined both within an iteration and between iterations
// This allows the graph to be executed for any number of iterations

struct TraceFile {
    bool enabled;
    std::string filepath;
    FILE* fp;
    Timer timer;
    void trace(const Task* task, const std::string old_state, const std::string new_state) const;
};

// Which halo regions of which fields are in sync (exchanged and boundary conditions applied).
// Carried between task graphs generated from DSL compute steps, see compute_steps.cc
typedef struct AcHaloSyncState {
    std::array<std::array<bool, NUM_FIELDS>, 27> in_sync{};
    int bc_graph = -1; // The AcDSLTaskGraph of the boundary conditions applied to the halos in sync
    bool operator==(const AcHaloSyncState& other) const
    {
        return in_sync == other.in_sync && bc_graph == other.bc_graph;
    }
} AcHaloSyncState;

// The halo sync state left by the previously executed task graph, empty if fields were written since
AcHaloSyncState acGridGetHaloSyncState();

struct AcTaskGraph {
    std::array<bool, NUM_VTXBUF_HANDLES+NUM_PROFILES> device_swaps;
    std::vector<std::shared_ptr<Task>> all_tasks;
    std::vector<std::shared_ptr<ComputeTask>> comp_tasks;
    std::vector<std::shared_ptr<HaloExchangeTask>> halo_tasks;

    AcBoundary periodic_boundaries;

    TraceFile trace_file;

    // Set for task graphs generated from DSL compute steps. Other task graphs reset the halo sync state
    bool tracks_halo_sync = false;
    AcHaloSyncState halo_sync_assumed{};                // Halos the graph assumes to be in sync when it starts
    AcHaloSyncState halo_sync_provided{};               // Halos the graph leaves in sync
    std::array<bool, NUM_FIELDS> halo_sync_invalidated{}; // Fields whose halos the graph can leave out of sync
    // The same graph without assumptions, executed instead if halo_sync_assumed does not hold
    std::function<AcTaskGraph*()> get_cold_variant{};
};

AcBoundary boundary_from_normal(int3 normal);
int3 normal_from_boundary(AcBoundary boundary);
AcTaskDefinition convert_iter_to_normal_compute(AcTaskDefinition op, int step_num);
typedef struct LoadKernelParamsFunc{std::function<void(ParamLoadingInfo)> loader;} LoadKernelParamsFunc;
// Frees the memory of all task definitions; they can not be used afterwards
void acFreeTaskDefinitions();
