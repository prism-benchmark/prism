(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [dump_input.py:72] Dumping input data for V1 LLM engine (v0.12.0) with config: model='LiquidAI/LFM2.5-8B-A1B', speculative_config=None, tokenizer='LiquidAI/LFM2.5-8B-A1B', skip_tokenizer_init=False, tokenizer_mode=auto, revision=None, tokenizer_revision=None, trust_remote_code=False, dtype=torch.bfloat16, max_seq_len=32768, download_dir=None, load_format=auto, tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=2, disable_custom_all_reduce=False, quantization=None, enforce_eager=False, kv_cache_dtype=auto, device_config=cuda, structured_outputs_config=StructuredOutputsConfig(backend='auto', disable_fallback=False, disable_any_whitespace=False, disable_additional_properties=False, reasoning_parser='', reasoning_parser_plugin='', enable_in_reasoning=False), observability_config=ObservabilityConfig(show_hidden_metrics_for_version=None, otlp_traces_endpoint=None, collect_detailed_traces=None, kv_cache_metrics=False, kv_cache_metrics_sample=0.01), seed=0, served_model_name=LiquidAI/LFM2.5-8B-A1B, enable_prefix_caching=False, enable_chunked_prefill=True, pooler_config=None, compilation_config={'level': None, 'mode': <CompilationMode.VLLM_COMPILE: 3>, 'debug_dump_path': None, 'cache_dir': '/home/25thanh.tk/.cache/vllm/torch_compile_cache/54b42a9acf', 'compile_cache_save_format': 'binary', 'backend': 'inductor', 'custom_ops': ['none'], 'splitting_ops': ['vllm::unified_attention', 'vllm::unified_attention_with_output', 'vllm::unified_mla_attention', 'vllm::unified_mla_attention_with_output', 'vllm::mamba_mixer2', 'vllm::mamba_mixer', 'vllm::short_conv', 'vllm::linear_attention', 'vllm::plamo2_mamba_mixer', 'vllm::gdn_attention_core', 'vllm::kda_attention', 'vllm::sparse_attn_indexer'], 'compile_mm_encoder': False, 'compile_sizes': [], 'inductor_compile_config': {'enable_auto_functionalized_v2': False, 'combo_kernels': True, 'benchmark_combo_kernel': True}, 'inductor_passes': {}, 'cudagraph_mode': <CUDAGraphMode.FULL_AND_PIECEWISE: (2, 1)>, 'cudagraph_num_of_warmups': 1, 'cudagraph_capture_sizes': [1, 2, 4, 8, 16], 'cudagraph_copy_inputs': False, 'cudagraph_specialize_lora': True, 'use_inductor_graph_partition': False, 'pass_config': {'fuse_norm_quant': False, 'fuse_act_quant': False, 'fuse_attn_quant': False, 'eliminate_noops': True, 'enable_sp': False, 'fuse_gemm_comms': False, 'fuse_allreduce_rms': False}, 'max_cudagraph_capture_size': 16, 'dynamic_shapes_config': {'type': <DynamicShapesType.BACKED: 'backed'>}, 'local_cache_dir': '/home/25thanh.tk/.cache/vllm/torch_compile_cache/54b42a9acf/rank_0_0/backbone'},
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [dump_input.py:79] Dumping scheduler output for model execution: SchedulerOutput(scheduled_new_reqs=[], scheduled_cached_reqs=CachedRequestData(req_ids=['chatcmpl-9a96e3dd1599ae22', 'chatcmpl-94feddaf68dcbb71', 'chatcmpl-817ba4c14706b719'], resumed_req_ids=[], new_token_ids=[], all_token_ids={}, new_block_ids=[null, [[], [], [], [579]], null], num_computed_tokens=[1982, 1568, 1524], num_output_tokens=[555, 276, 64]), num_scheduled_tokens={chatcmpl-9a96e3dd1599ae22: 1, chatcmpl-94feddaf68dcbb71: 1, chatcmpl-817ba4c14706b719: 1}, total_num_scheduled_tokens=3, scheduled_spec_decode_tokens={}, scheduled_encoder_inputs={}, num_common_prefix_blocks=[0, 0, 0, 0], finished_req_ids=[], free_encoder_mm_hashes=[], preempted_req_ids=[], pending_structured_output_tokens=false, kv_connector_metadata=null, ec_connector_metadata=null)
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [dump_input.py:81] Dumping scheduler stats: SchedulerStats(num_running_reqs=3, num_waiting_reqs=0, step_counter=0, current_wave=0, kv_cache_usage=0.004976030098913786, prefix_cache_stats=PrefixCacheStats(reset=False, requests=0, queries=0, hits=0, preempted_requests=0, preempted_queries=0, preempted_hits=0), connector_prefix_cache_stats=None, kv_cache_eviction_events=[], spec_decoding_stats=None, kv_connector_stats=None, waiting_lora_adapters={}, running_lora_adapters={})
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845] EngineCore encountered a fatal error.
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845] Traceback (most recent call last):
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/vllm/v1/engine/core.py", line 836, in run_engine_core
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]     engine_core.run_busy_loop()
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]     ~~~~~~~~~~~~~~~~~~~~~~~~~^^
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/vllm/v1/engine/core.py", line 1214, in run_busy_loop
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]     executed = self._process_engine_step()
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/vllm/v1/engine/core.py", line 892, in _process_engine_step
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]     outputs, model_executed = self.step_fn()
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]                               ~~~~~~~~~~~~^^
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/vllm/v1/engine/core.py", line 346, in step
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]     model_output = future.result()
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]   File "/home/25thanh.tk/miniconda3/lib/python3.13/concurrent/futures/_base.py", line 449, in result
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]     return self.__get_result()
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]            ~~~~~~~~~~~~~~~~~^^
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]   File "/home/25thanh.tk/miniconda3/lib/python3.13/concurrent/futures/_base.py", line 401, in __get_result
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]     raise self._exception
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/vllm/v1/executor/uniproc_executor.py", line 79, in collective_rpc
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]     result = run_method(self.driver_worker, method, args, kwargs)
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/vllm/v1/serial_utils.py", line 479, in run_method
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]     return func(*args, **kwargs)
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/vllm/v1/worker/worker_base.py", line 369, in execute_model
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]     return self.worker.execute_model(scheduler_output, *args, **kwargs)
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]            ~~~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/torch/utils/_contextlib.py", line 120, in decorate_context
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]     return func(*args, **kwargs)
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/vllm/v1/worker/gpu_worker.py", line 591, in execute_model
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]     output = self.model_runner.execute_model(
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]         scheduler_output, intermediate_tensors
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]     )
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/torch/utils/_contextlib.py", line 120, in decorate_context
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]     return func(*args, **kwargs)
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/vllm/v1/worker/gpu_model_runner.py", line 2995, in execute_model
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]     model_output = self._model_forward(
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]         input_ids=input_ids,
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]     ...<3 lines>...
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]         **model_kwargs,
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]     )
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/vllm/v1/worker/gpu_model_runner.py", line 2736, in _model_forward
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]     return self.model(
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]            ~~~~~~~~~~^
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]         input_ids=input_ids,
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]         ^^^^^^^^^^^^^^^^^^^^
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]     ...<3 lines>...
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]         **model_kwargs,
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]         ^^^^^^^^^^^^^^^
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]     )
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]     ^
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/vllm/compilation/cuda_graph.py", line 126, in __call__
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]     return self.runnable(*args, **kwargs)
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]            ~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/torch/nn/modules/module.py", line 1775, in _wrapped_call_impl
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]     return self._call_impl(*args, **kwargs)
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]            ~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/torch/nn/modules/module.py", line 1786, in _call_impl
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]     return forward_call(*args, **kwargs)
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/vllm/model_executor/models/lfm2_moe.py", line 729, in forward
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]     hidden_states = self.model(
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]         input_ids, positions, intermediate_tensors, inputs_embeds
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]     )
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/vllm/compilation/decorators.py", line 433, in __call__
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]     return TorchCompileWithNoGuardsWrapper.__call__(self, *args, **kwargs)
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]            ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/vllm/compilation/wrapper.py", line 174, in __call__
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]     return self.forward(*args, **kwargs)
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]            ~~~~~~~~~~~~^^^^^^^^^^^^^^^^^
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/vllm/model_executor/models/lfm2_moe.py", line 457, in forward
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]     def forward(
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/torch/_dynamo/eval_frame.py", line 1044, in _fn
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]     return fn(*args, **kwargs)
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/vllm/compilation/caching.py", line 54, in __call__
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]     return self.optimized_call(*args, **kwargs)
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]            ~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/torch/fx/graph_module.py", line 837, in call_wrapped
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]     return self._wrapped_call(self, *args, **kwargs)
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]            ~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/torch/fx/graph_module.py", line 413, in __call__
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]     raise e
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/torch/fx/graph_module.py", line 400, in __call__
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]     return super(self.cls, obj).__call__(*args, **kwargs)  # type: ignore[misc]
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]            ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/torch/nn/modules/module.py", line 1775, in _wrapped_call_impl
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]     return self._call_impl(*args, **kwargs)
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]            ~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/torch/nn/modules/module.py", line 1786, in _call_impl
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]     return forward_call(*args, **kwargs)
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]   File "<eval_with_key>.50", line 112, in forward
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]     submod_1 = self.submod_1(getitem, s72, getitem_1);  getitem = submod_1 = None
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/torch/fx/graph_module.py", line 837, in call_wrapped
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]     return self._wrapped_call(self, *args, **kwargs)
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]            ~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/torch/fx/graph_module.py", line 413, in __call__
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]     raise e
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/torch/fx/graph_module.py", line 400, in __call__
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]     return super(self.cls, obj).__call__(*args, **kwargs)  # type: ignore[misc]
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]            ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/torch/nn/modules/module.py", line 1775, in _wrapped_call_impl
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]     return self._call_impl(*args, **kwargs)
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]            ~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/torch/nn/modules/module.py", line 1786, in _call_impl
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]     return forward_call(*args, **kwargs)
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]   File "<eval_with_key>.2", line 5, in forward
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]     short_conv = torch.ops.vllm.short_conv(x_3, output, 'model.layers.0.conv');  x_3 = output = short_conv = None
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/torch/_ops.py", line 1255, in __call__
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]     return self._op(*args, **kwargs)
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]            ~~~~~~~~^^^^^^^^^^^^^^^^^
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/vllm/model_executor/layers/mamba/short_conv.py", line 239, in short_conv
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]     self.forward_cuda(hidden_states=hidden_states, output=output)
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]     ~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/vllm/model_executor/layers/mamba/short_conv.py", line 163, in forward_cuda
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]     state_indices_tensor_d, state_indices_tensor_p = torch.split(
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]                                                      ~~~~~~~~~~~^
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]         state_indices_tensor,
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]         ^^^^^^^^^^^^^^^^^^^^^
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]         [num_decodes, num_prefills],
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]         dim=0,
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]         ^^^^^^
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]     )
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]     ^
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/torch/functional.py", line 173, in split
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]     return tensor.split(split_size_or_sections, dim)
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]            ~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/torch/_tensor.py", line 1030, in split
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]     return torch._VF.split_with_sizes(self, split_size, dim)
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845]            ~~~~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^
(EngineCore_DP0 pid=1811341) ERROR 06-14 04:00:44 [core.py:845] RuntimeError: split_with_sizes expects split_sizes to sum exactly to 4 (input tensor's size at dimension 0), but got split_sizes=[3, 0]
(APIServer pid=1809352) ERROR 06-14 04:00:44 [async_llm.py:546] AsyncLLM output_handler failed.
(APIServer pid=1809352) ERROR 06-14 04:00:44 [async_llm.py:546] Traceback (most recent call last):
(APIServer pid=1809352) ERROR 06-14 04:00:44 [async_llm.py:546]   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/vllm/v1/engine/async_llm.py", line 498, in output_handler
(APIServer pid=1809352) ERROR 06-14 04:00:44 [async_llm.py:546]     outputs = await engine_core.get_output_async()
(APIServer pid=1809352) ERROR 06-14 04:00:44 [async_llm.py:546]               ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(APIServer pid=1809352) ERROR 06-14 04:00:44 [async_llm.py:546]   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/vllm/v1/engine/core_client.py", line 885, in get_output_async
(APIServer pid=1809352) ERROR 06-14 04:00:44 [async_llm.py:546]     raise self._format_exception(outputs) from None
(APIServer pid=1809352) ERROR 06-14 04:00:44 [async_llm.py:546] vllm.v1.engine.exceptions.EngineDeadError: EngineCore encountered an issue. See stack trace (above) for the root cause.
(APIServer pid=1809352) INFO:     127.0.0.1:40398 - "POST /v1/chat/completions HTTP/1.1" 500 Internal Server Error
(APIServer pid=1809352) INFO:     127.0.0.1:40392 - "POST /v1/chat/completions HTTP/1.1" 500 Internal Server Error
(EngineCore_DP0 pid=1811341) Process EngineCore_DP0:
(APIServer pid=1809352) INFO:     127.0.0.1:40390 - "POST /v1/chat/completions HTTP/1.1" 500 Internal Server Error
(APIServer pid=1809352) INFO:     127.0.0.1:40396 - "POST /v1/chat/completions HTTP/1.1" 500 Internal Server Error
(EngineCore_DP0 pid=1811341) Traceback (most recent call last):
(EngineCore_DP0 pid=1811341)   File "/home/25thanh.tk/miniconda3/lib/python3.13/multiprocessing/process.py", line 313, in _bootstrap
(EngineCore_DP0 pid=1811341)     self.run()
(EngineCore_DP0 pid=1811341)     ~~~~~~~~^^
(EngineCore_DP0 pid=1811341)   File "/home/25thanh.tk/miniconda3/lib/python3.13/multiprocessing/process.py", line 108, in run
(EngineCore_DP0 pid=1811341)     self._target(*self._args, **self._kwargs)
(EngineCore_DP0 pid=1811341)     ~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(EngineCore_DP0 pid=1811341)   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/vllm/v1/engine/core.py", line 847, in run_engine_core
(EngineCore_DP0 pid=1811341)     raise e
(EngineCore_DP0 pid=1811341)   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/vllm/v1/engine/core.py", line 836, in run_engine_core
(EngineCore_DP0 pid=1811341)     engine_core.run_busy_loop()
(EngineCore_DP0 pid=1811341)     ~~~~~~~~~~~~~~~~~~~~~~~~~^^
(EngineCore_DP0 pid=1811341)   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/vllm/v1/engine/core.py", line 1214, in run_busy_loop
(EngineCore_DP0 pid=1811341)     executed = self._process_engine_step()
(EngineCore_DP0 pid=1811341)   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/vllm/v1/engine/core.py", line 892, in _process_engine_step
(EngineCore_DP0 pid=1811341)     outputs, model_executed = self.step_fn()
(EngineCore_DP0 pid=1811341)                               ~~~~~~~~~~~~^^
(EngineCore_DP0 pid=1811341)   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/vllm/v1/engine/core.py", line 346, in step
(EngineCore_DP0 pid=1811341)     model_output = future.result()
(EngineCore_DP0 pid=1811341)   File "/home/25thanh.tk/miniconda3/lib/python3.13/concurrent/futures/_base.py", line 449, in result
(EngineCore_DP0 pid=1811341)     return self.__get_result()
(EngineCore_DP0 pid=1811341)            ~~~~~~~~~~~~~~~~~^^
(EngineCore_DP0 pid=1811341)   File "/home/25thanh.tk/miniconda3/lib/python3.13/concurrent/futures/_base.py", line 401, in __get_result
(EngineCore_DP0 pid=1811341)     raise self._exception
(EngineCore_DP0 pid=1811341)   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/vllm/v1/executor/uniproc_executor.py", line 79, in collective_rpc
(EngineCore_DP0 pid=1811341)     result = run_method(self.driver_worker, method, args, kwargs)
(EngineCore_DP0 pid=1811341)   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/vllm/v1/serial_utils.py", line 479, in run_method
(EngineCore_DP0 pid=1811341)     return func(*args, **kwargs)
(EngineCore_DP0 pid=1811341)   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/vllm/v1/worker/worker_base.py", line 369, in execute_model
(EngineCore_DP0 pid=1811341)     return self.worker.execute_model(scheduler_output, *args, **kwargs)
(EngineCore_DP0 pid=1811341)            ~~~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(EngineCore_DP0 pid=1811341)   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/torch/utils/_contextlib.py", line 120, in decorate_context
(EngineCore_DP0 pid=1811341)     return func(*args, **kwargs)
(EngineCore_DP0 pid=1811341)   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/vllm/v1/worker/gpu_worker.py", line 591, in execute_model
(EngineCore_DP0 pid=1811341)     output = self.model_runner.execute_model(
(EngineCore_DP0 pid=1811341)         scheduler_output, intermediate_tensors
(EngineCore_DP0 pid=1811341)     )
(EngineCore_DP0 pid=1811341)   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/torch/utils/_contextlib.py", line 120, in decorate_context
(EngineCore_DP0 pid=1811341)     return func(*args, **kwargs)
(EngineCore_DP0 pid=1811341)   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/vllm/v1/worker/gpu_model_runner.py", line 2995, in execute_model
(EngineCore_DP0 pid=1811341)     model_output = self._model_forward(
(EngineCore_DP0 pid=1811341)         input_ids=input_ids,
(EngineCore_DP0 pid=1811341)     ...<3 lines>...
(EngineCore_DP0 pid=1811341)         **model_kwargs,
(EngineCore_DP0 pid=1811341)     )
(EngineCore_DP0 pid=1811341)   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/vllm/v1/worker/gpu_model_runner.py", line 2736, in _model_forward
(EngineCore_DP0 pid=1811341)     return self.model(
(EngineCore_DP0 pid=1811341)            ~~~~~~~~~~^
(EngineCore_DP0 pid=1811341)         input_ids=input_ids,
(EngineCore_DP0 pid=1811341)         ^^^^^^^^^^^^^^^^^^^^
(EngineCore_DP0 pid=1811341)     ...<3 lines>...
(EngineCore_DP0 pid=1811341)         **model_kwargs,
(EngineCore_DP0 pid=1811341)         ^^^^^^^^^^^^^^^
(EngineCore_DP0 pid=1811341)     )
(EngineCore_DP0 pid=1811341)     ^
(EngineCore_DP0 pid=1811341)   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/vllm/compilation/cuda_graph.py", line 126, in __call__
(EngineCore_DP0 pid=1811341)     return self.runnable(*args, **kwargs)
(EngineCore_DP0 pid=1811341)            ~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^
(EngineCore_DP0 pid=1811341)   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/torch/nn/modules/module.py", line 1775, in _wrapped_call_impl
(EngineCore_DP0 pid=1811341)     return self._call_impl(*args, **kwargs)
(EngineCore_DP0 pid=1811341)            ~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^
(EngineCore_DP0 pid=1811341)   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/torch/nn/modules/module.py", line 1786, in _call_impl
(EngineCore_DP0 pid=1811341)     return forward_call(*args, **kwargs)
(EngineCore_DP0 pid=1811341)   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/vllm/model_executor/models/lfm2_moe.py", line 729, in forward
(EngineCore_DP0 pid=1811341)     hidden_states = self.model(
(EngineCore_DP0 pid=1811341)         input_ids, positions, intermediate_tensors, inputs_embeds
(EngineCore_DP0 pid=1811341)     )
(EngineCore_DP0 pid=1811341)   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/vllm/compilation/decorators.py", line 433, in __call__
(EngineCore_DP0 pid=1811341)     return TorchCompileWithNoGuardsWrapper.__call__(self, *args, **kwargs)
(EngineCore_DP0 pid=1811341)            ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^
(EngineCore_DP0 pid=1811341)   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/vllm/compilation/wrapper.py", line 174, in __call__
(EngineCore_DP0 pid=1811341)     return self.forward(*args, **kwargs)
(EngineCore_DP0 pid=1811341)            ~~~~~~~~~~~~^^^^^^^^^^^^^^^^^
(EngineCore_DP0 pid=1811341)   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/vllm/model_executor/models/lfm2_moe.py", line 457, in forward
(EngineCore_DP0 pid=1811341)     def forward(
(EngineCore_DP0 pid=1811341)   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/torch/_dynamo/eval_frame.py", line 1044, in _fn
(EngineCore_DP0 pid=1811341)     return fn(*args, **kwargs)
(EngineCore_DP0 pid=1811341)   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/vllm/compilation/caching.py", line 54, in __call__
(EngineCore_DP0 pid=1811341)     return self.optimized_call(*args, **kwargs)
(EngineCore_DP0 pid=1811341)            ~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^
(EngineCore_DP0 pid=1811341)   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/torch/fx/graph_module.py", line 837, in call_wrapped
(EngineCore_DP0 pid=1811341)     return self._wrapped_call(self, *args, **kwargs)
(EngineCore_DP0 pid=1811341)            ~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^
(EngineCore_DP0 pid=1811341)   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/torch/fx/graph_module.py", line 413, in __call__
(EngineCore_DP0 pid=1811341)     raise e
(EngineCore_DP0 pid=1811341)   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/torch/fx/graph_module.py", line 400, in __call__
(EngineCore_DP0 pid=1811341)     return super(self.cls, obj).__call__(*args, **kwargs)  # type: ignore[misc]
(EngineCore_DP0 pid=1811341)            ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^
(EngineCore_DP0 pid=1811341)   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/torch/nn/modules/module.py", line 1775, in _wrapped_call_impl
(EngineCore_DP0 pid=1811341)     return self._call_impl(*args, **kwargs)
(EngineCore_DP0 pid=1811341)            ~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^
(EngineCore_DP0 pid=1811341)   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/torch/nn/modules/module.py", line 1786, in _call_impl
(EngineCore_DP0 pid=1811341)     return forward_call(*args, **kwargs)
(EngineCore_DP0 pid=1811341)   File "<eval_with_key>.50", line 112, in forward
(EngineCore_DP0 pid=1811341)     submod_1 = self.submod_1(getitem, s72, getitem_1);  getitem = submod_1 = None
(EngineCore_DP0 pid=1811341)   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/torch/fx/graph_module.py", line 837, in call_wrapped
(EngineCore_DP0 pid=1811341)     return self._wrapped_call(self, *args, **kwargs)
(EngineCore_DP0 pid=1811341)            ~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^
(EngineCore_DP0 pid=1811341)   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/torch/fx/graph_module.py", line 413, in __call__
(EngineCore_DP0 pid=1811341)     raise e
(EngineCore_DP0 pid=1811341)   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/torch/fx/graph_module.py", line 400, in __call__
(EngineCore_DP0 pid=1811341)     return super(self.cls, obj).__call__(*args, **kwargs)  # type: ignore[misc]
(EngineCore_DP0 pid=1811341)            ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^
(EngineCore_DP0 pid=1811341)   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/torch/nn/modules/module.py", line 1775, in _wrapped_call_impl
(EngineCore_DP0 pid=1811341)     return self._call_impl(*args, **kwargs)
(EngineCore_DP0 pid=1811341)            ~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^
(EngineCore_DP0 pid=1811341)   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/torch/nn/modules/module.py", line 1786, in _call_impl
(EngineCore_DP0 pid=1811341)     return forward_call(*args, **kwargs)
(EngineCore_DP0 pid=1811341)   File "<eval_with_key>.2", line 5, in forward
(EngineCore_DP0 pid=1811341)     short_conv = torch.ops.vllm.short_conv(x_3, output, 'model.layers.0.conv');  x_3 = output = short_conv = None
(EngineCore_DP0 pid=1811341)   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/torch/_ops.py", line 1255, in __call__
(EngineCore_DP0 pid=1811341)     return self._op(*args, **kwargs)
(EngineCore_DP0 pid=1811341)            ~~~~~~~~^^^^^^^^^^^^^^^^^
(EngineCore_DP0 pid=1811341)   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/vllm/model_executor/layers/mamba/short_conv.py", line 239, in short_conv
(EngineCore_DP0 pid=1811341)     self.forward_cuda(hidden_states=hidden_states, output=output)
(EngineCore_DP0 pid=1811341)     ~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(EngineCore_DP0 pid=1811341)   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/vllm/model_executor/layers/mamba/short_conv.py", line 163, in forward_cuda
(EngineCore_DP0 pid=1811341)     state_indices_tensor_d, state_indices_tensor_p = torch.split(
(EngineCore_DP0 pid=1811341)                                                      ~~~~~~~~~~~^
(EngineCore_DP0 pid=1811341)         state_indices_tensor,
(EngineCore_DP0 pid=1811341)         ^^^^^^^^^^^^^^^^^^^^^
(EngineCore_DP0 pid=1811341)         [num_decodes, num_prefills],
(EngineCore_DP0 pid=1811341)         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(EngineCore_DP0 pid=1811341)         dim=0,
(EngineCore_DP0 pid=1811341)         ^^^^^^
(EngineCore_DP0 pid=1811341)     )
(EngineCore_DP0 pid=1811341)     ^
(EngineCore_DP0 pid=1811341)   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/torch/functional.py", line 173, in split
(EngineCore_DP0 pid=1811341)     return tensor.split(split_size_or_sections, dim)
(EngineCore_DP0 pid=1811341)            ~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(EngineCore_DP0 pid=1811341)   File "/home/25thanh.tk/miniconda3/lib/python3.13/site-packages/torch/_tensor.py", line 1030, in split
(EngineCore_DP0 pid=1811341)     return torch._VF.split_with_sizes(self, split_size, dim)
(EngineCore_DP0 pid=1811341)            ~~~~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^
(EngineCore_DP0 pid=1811341) RuntimeError: split_with_sizes expects split_sizes to sum exactly to 4 (input tensor's size at dimension 0), but got split_sizes=[3, 0]
[rank0]:[W614 04:00:45.350196047 ProcessGroupNCCL.cpp:1524] Warning: WARNING: destroy_process_group() was not called before program exit, which can leak resources. For more info, please see https://pytorch.org/docs/stable/distributed.html#shutdown (function operator())
nanobind: leaked 6 instances!
 - leaked instance 0x7fe3aea7e9e8 of type "xgrammar.xgrammar_bindings.CompiledGrammar"
 - leaked instance 0x7fe3aec29548 of type "xgrammar.xgrammar_bindings.CompiledGrammar"
 - leaked instance 0x7fe3aeeabf48 of type "xgrammar.xgrammar_bindings.CompiledGrammar"
 - leaked instance 0x7fe3aec2b828 of type "xgrammar.xgrammar_bindings.GrammarMatcher"
 - leaked instance 0x7fe3aea7c678 of type "xgrammar.xgrammar_bindings.GrammarMatcher"
 - leaked instance 0x7fe3adfe5b78 of type "xgrammar.xgrammar_bindings.GrammarMatcher"