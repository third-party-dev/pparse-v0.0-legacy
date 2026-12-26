
›
ge_task.protodomi"Ÿ
ModelTaskDef
version (	Rversion0
attr	 (2.domi.ModelTaskDef.AttrEntryRattr!
task
 (2.domi.TaskDefRtask
memory_size (R
memorySize

stream_num (R	streamNum
	event_num (ReventNum
weight_size (R
weightSize
op (Rop
	base_addr (RbaseAddr
weight_addr (R
weightAddr
	batch_num (RbatchNum7
	AttrEntry
key (	Rkey
value (	Rvalue:8"¾
TaskDef
id (Rid
type (Rtype
	stream_id
 (RstreamId
event_id (ReventId'
kernel (2.domi.KernelDefRkernel.
	kernel_ex (2.domi.KernelExDefRkernelEx4
kernel_hccl (2.domi.KernelHcclDefR
kernelHccl+
event_ex (2.domi.EventExDefReventEx:
log_timestamp (2.domi.LogTimeStampDefRlogTimestamp
label_id (RlabelId7
memcpy_async (2.domi.MemcpyAsyncDefRmemcpyAsync:
stream_switch  (2.domi.StreamSwitchDefRstreamSwitch:
stream_active! (2.domi.StreamActiveDefRstreamActive
private_def" (R
privateDef/
ops_kernel_store_ptr# (RopsKernelStorePtr>
stream_switch_n$ (2.domi.StreamSwitchNDefRstreamSwitchN.
	label_set% (2.domi.LabelSetDefRlabelSet8
label_goto_ex& (2.domi.LabelGotoExDefRlabelGotoExN
label_switch_by_index' (2.domi.LabelSwitchByIndexDefRlabelSwitchByIndexG
kernel_with_handle( (2.domi.KernelDefWithHandleRkernelWithHandle"ï
	KernelDef-
context (2.domi.KernelContextRcontext
	stub_func
 (	RstubFunc
	block_dim (RblockDim
	args_size (RargsSize
args (Rargs
sm_desc (RsmDesc
	flowtable (R	flowtable
so_name (	RsoName
kernel_name (	R
kernelName&
kernel_ext_info (RkernelExtInfo/
kernel_ext_info_size (RkernelExtInfoSize"«
KernelDefWithHandle-
context (2.domi.KernelContextRcontext
handle
 (Rhandle
dev_func (	RdevFunc
	block_dim (RblockDim
	args_size (RargsSize
args (Rargs
sm_desc (RsmDesc.
original_kernel_key (	RoriginalKernelKey
	node_info (	RnodeInfo"‘
KernelContext
kernel_type (R
kernelType
op_id (RopId$
kernel_func_id (RkernelFuncId
op_index (RopIndex!
is_flowtable (RisFlowtable
args_offset (R
argsOffset

args_count (R	argsCount&
origin_op_index (RoriginOpIndex"‹
KernelExDef
flags (Rflags
op_index (RopIndex
	args_size (RargsSize
args (Rargs
	task_info (RtaskInfo$
task_info_size (RtaskInfoSize&
kernel_ext_info (RkernelExtInfo/
kernel_ext_info_size (RkernelExtInfoSize"G
KernelHcclDef
op_index (RopIndex
	hccl_type	 (	RhcclType"F

EventExDef
op_index (RopIndex

event_type (R	eventType"S
LogTimeStampDef
logid (Rlogid
notify (Rnotify
flat (Rflat"’
MemcpyAsyncDef
dst (Rdst
dst_max (RdstMax
src (Rsrc
count (Rcount
kind (Rkind
op_index (RopIndex"¢
StreamSwitchDef
op_index (RopIndex$
true_stream_id (RtrueStreamId
value (Rvalue
	value_ptr (RvaluePtr
	data_type (RdataType"V
StreamActiveDef
op_index (RopIndex(
active_stream_id (RactiveStreamId"Ê
StreamSwitchNDef
op_index (RopIndex
size (Rsize!
target_value (RtargetValue$
true_stream_id (RtrueStreamId!
element_size (RelementSize
	data_type (RdataType"^
LabelSetDef
op_index (RopIndex
label_id (RlabelId
model_id (RmodelId"a
LabelGotoExDef
op_index (RopIndex
label_id (RlabelId
model_id (RmodelId"O
LabelSwitchByIndexDef
op_index (RopIndex
	label_max (RlabelMaxbproto3úÿÿÿ.domi.ModelTaskDef