require_relative 'rx7900xtx/base'
require_relative 'rx7900xtx/core'
require_relative 'rx7900xtx/models'
require_relative 'rx7900xtx/chat'
require_relative 'rx7900xtx/prompt_cache'

class Citri::Engine::Qwen4::RX7900XTX
  include Citri::OpenAI

  def self.valid_options
    {
      '-m, --model SPEC' => "#{Models::PRESETS.keys.join(' or ')}, downloaded from the Hugging Face Hub, or the first shard of a local GGUF (default #{Models::DEFAULT})",
      '--context-size N' => 'Context capacity in tokens (default 262144)',
      '--gpu INDEX' => 'Vulkan GPU index (default: an RX 7900 XTX, else another RDNA3 Radeon)',
      '--draft FILE' => 'Use this Q8_0 or BF16 DFlash2 drafter (default: the preset\'s, gufo-org\'s BF16)',
      '--disable-draft' => 'Decode without a drafter',
      '--mmproj FILE' => 'Accept images, encoded with this vision projector GGUF (default: the preset\'s)',
      '--disable-vision' => 'Accept no images',
      '--looped FILE' => 'Use the three-pass Qwen4 adapter (.safetensors, default off)',
      '--enable-langfix' => 'Apply LangFix v4 to answer tokens (default off)',
      '--model-id NAME' => 'Model ID reported by the API (default: the GGUF general.name)',
      '--max-output-tokens N' => 'Output token cap (default remaining context)',
      '--seed N' => 'Sampling seed (default random per request)',
      '--reasoning LEVEL' => "Qwen4 effort: #{Sampling::EFFORTS.join(', ')} (default #{Sampling::DEFAULT_EFFORT})",
      '--temperature N' => 'Sampling temperature (default 1.0, or 0.7 with reasoning off; 0 for greedy)',
      '--reasoning-temperature N' => 'Temperature during reasoning (defaults to --temperature)',
      '--top-p P' => 'Nucleus probability (default 0.95, or 0.80 with reasoning off)',
      '--top-k K' => 'Candidate count from 1 to 64 (default 20)',
      '--min-p P' => 'Minimum probability relative to the most likely token (default 0)',
      '--presence-penalty N' => 'Presence penalty for recent tokens (default 0, or 1.5 with reasoning off)',
      '--repetition-penalty N' => 'Repetition penalty for recent tokens (default 1)',
      '--cache-sessions N' => 'Cached sessions including the active one (default 4)',
      '--cache-storage MODE' => 'Prompt cache storage: file or ram (default ram)',
      '--cache-size MIB' => 'Prompt cache budget in MiB (default 4096)'
    }
  end

  attr_reader :model_id, :context_size, :default_seed, :max_output_tokens

  # Options arrive as strings from the command line; Ruby callers may pass
  # numbers and symbols.
  def initialize(model: Models::DEFAULT, context_size: 262_144, gpu: nil, draft: nil, vision: nil, mmproj: nil, looped: nil, langfix: false, model_id: nil,
                 max_output_tokens: nil, seed: nil, reasoning: Sampling::DEFAULT_EFFORT, temperature: nil, reasoning_temperature: nil,
                 top_p: nil, top_k: nil, min_p: nil, presence_penalty: nil, repetition_penalty: nil,
                 cache_sessions: 4, cache_storage: :ram, cache_size: 4096)
    @context_size = integer('context-size', context_size)
    raise ArgumentError, 'context-size must be positive' unless @context_size.positive?
    raise ArgumentError, 'draft must be a file, enabled or disabled' unless [nil, true, false].include?(draft) || draft.is_a?(String)
    raise ArgumentError, 'vision must be enabled or disabled' unless [nil, true, false].include?(vision)
    model, draft, mmproj = Models.resolve(model, draft, vision, mmproj)
    gpu_index = integer('gpu', gpu) if gpu
    raise ArgumentError, 'GPU index must be nonnegative' if gpu_index&.negative?
    raise ArgumentError, 'draft file not found' if draft && !File.file?(draft)
    raise ArgumentError, 'mmproj file not found' if mmproj && !File.file?(mmproj)
    raise ArgumentError, 'langfix must be enabled or disabled' unless [true, false].include?(langfix)
    raise ArgumentError, "reasoning must be one of #{Sampling::EFFORTS.join(', ')}" unless Sampling::EFFORTS.include?(reasoning)
    @max_output_tokens = integer('max-output-tokens', max_output_tokens) if max_output_tokens
    raise ArgumentError, 'max-output-tokens must be positive' if @max_output_tokens && !@max_output_tokens.positive?
    @default_seed = integer('seed', seed) if seed
    sessions = integer('cache-sessions', cache_sessions)
    raise ArgumentError, 'cache-sessions must be positive' unless sessions.positive?
    storage = cache_storage.to_sym
    raise ArgumentError, 'cache-storage must be file or ram' unless %i[file ram].include?(storage)
    budget = integer('cache-size', cache_size)
    raise ArgumentError, 'cache-size must be nonnegative' if budget.negative?
    @sampling_options = {temperature: temperature, reasoning_temperature: reasoning_temperature, top_p: top_p, min_p: min_p,
                         presence_penalty: presence_penalty, repetition_penalty: repetition_penalty}
                        .compact.transform_values { |v| Float(v) }
    @sampling_options[:top_k] = integer('top-k', top_k) if top_k
    @reasoning = reasoning
    @defaults = Sampling.new(reasoning: reasoning, draft: draft, **@sampling_options)
    @model = GGUF.new(model)
    Generation.validate_model(@model, @context_size)
    @model_id = model_id || @model.metadata.fetch('general.name', File.basename(model, '.gguf'))
    @draft = draft
    @vocab = Vocab.open(model)
    @end_thinking = Vocab.tokens(@vocab, '</think>').fetch(0)
    # Longest first, the order in which llama.cpp matches them.
    @specials = Vocab.specials(@vocab).sort_by { |_, text, _| -text.bytesize }
    @tool_start, @tool_end = %w[<tool_call> </tool_call>].map { |s| Vocab.tokens(@vocab,s).fetch(0) }
    @images = Images.new(mmproj,@vocab,@model.metadata.fetch('qwen4exp.embedding_length')) if mmproj
    @cache = PromptCache.new(@model,@vocab,@context_size,draft:draft,looped:looped,langfix:langfix,gpu_index:gpu_index,
                             sessions:sessions,ram_mib:budget,storage:storage,images:@images)
    @cache.allocate(@defaults)
    if @images && (room = @cache.room_for_images) < @images.gpu_bytes
      @vision_off = "images are off: the image encoder needs #{@images.gpu_bytes / 2**20} MiB of GPU memory and " \
                    "#{room / 2**20} MiB are free"
      warn "warning: #{@vision_off}"
      @cache.disable_images
      @images.close
      @images = nil
    end
  end

  # The prompt cache, for the core's session files (POST /slots).
  def prompt_cache = @cache

  def close
    @cache&.close
    @images&.close
    Vocab.close(@vocab) if @vocab
  end

  def properties
    {model_path: File.basename(@model.path),
     modalities: {vision: !!@images, audio: false, video: false},
     chat_template: @model.metadata['tokenizer.chat_template'],
     chat_template_caps: {reasoning_effort_levels: Sampling::EFFORTS},
     default_generation_settings: {n_ctx: @context_size, params: {reasoning_effort: @reasoning, seed: @default_seed || -1,
       n_predict: @max_output_tokens || -1, temperature: @defaults.temperature, reasoning_temperature: @defaults.reasoning_temperature,
       top_k: @defaults.top_k, top_p: @defaults.top_p, min_p: @defaults.min_p,
       presence_penalty: @defaults.presence_penalty, repeat_penalty: @defaults.repetition_penalty}}}
  end

  # images: the request's image bytes by index (Images#ids), encoded only
  # if prefill reaches them.
  Prepared = Struct.new(:ids, :sampling, :conversation, :thinking, :images) do
    def prompt_tokens = ids.size
  end

  def prepare(request)
    data = request.data
    if request.chat
      kwargs = data.fetch('chat_template_kwargs', {})
      raise ArgumentError, 'expected a chat_template_kwargs object' unless kwargs.is_a?(Hash)
      effort = @reasoning
      effort = kwargs['enable_thinking'] ? 'high' : 'off' if kwargs.key?('enable_thinking')
      effort = data['reasoning_effort'] if data['reasoning_effort']
    end
    sampling = Sampling.new(reasoning: effort, draft: @draft, **@sampling_options.merge(request.sampling))
    conversation = Chat.new(data['messages'], data.fetch('tools',[]), data.fetch('tool_choice','auto')) if request.chat
    text = request.chat ? conversation.prompt(sampling) : data['prompt']
    raise ArgumentError, 'expected a nonempty text prompt' unless text.is_a?(String) && !text.empty?
    ids = request.chat ? Chat.tokens(@vocab, @specials, text) : Vocab.tokens(@vocab, text)
    ids, images = with_images(ids, conversation.images) if request.chat
    Prepared.new(ids, sampling, conversation, request.chat && effort != 'off', images || {})
  end

  # Reasoning runs until </think>; a <tool_call> block in the answer becomes
  # a function call when the request has tools.
  def complete(prepared, request, limit, timings)
    ids, conversation, thinking = prepared.ids, prepared.conversation, prepared.thinking
    stops = request.stops
    field = thinking ? :reasoning_content : :content
    emit = proc { |s| yield field,s }
    output = Output.new(stops, &emit)
    call_bytes = nil
    calls = 0
    reason = with_images_of(prepared) { catch(:stop) do
      @cache.generate(ids, limit, sampling: prepared.sampling, seed: request.seed, reuse: request.reuse, key: request.cache_key,
                      timings: timings) do |id|
        timings.record_token
        if call_bytes && id == @tool_end
          body = call_bytes.force_encoding('UTF-8').scrub
          if (call = conversation.parse_call(body))
            yield :tool_calls, [call.merge(index: calls)]
            calls += 1
          else
            throw :stop, 'stop' unless output.write("<tool_call>#{body}</tool_call>")
          end
          call_bytes = nil
        elsif call_bytes
          call_bytes << Vocab.piece(@vocab,id)
        elsif id == @tool_start && !thinking && conversation && !conversation.tools.empty?
          output.finish
          output = Output.new(stops, &emit)
          call_bytes = +''.b
        elsif thinking && id == @end_thinking
          output.finish
          field = :content
          thinking = false
          output = Output.new(stops, &emit)
        else
          throw :stop, 'stop' unless output.write(Vocab.piece(@vocab,id))
        end
      end
      throw :stop, 'stop' if call_bytes && !output.write('<tool_call>'.b + call_bytes)
      output.finish
      if timings.predicted_n == limit
        'length'
      elsif calls.positive?
        'tool_calls'
      else
        'stop'
      end
    end }
    [reason, @cache.cached_tokens]
  end

  private

  def integer(name, value)
    value.is_a?(Integer) ? value : Integer(value, 10)
  rescue ArgumentError, TypeError
    raise ArgumentError, "#{name} must be an integer"
  end

  # Each <|image_pad|> of an image part becomes that image's tokens.
  # Returns the IDs with each image's tokens in place of its marker, and the
  # images' bytes by index. Images are only tokenized here; the prompt cache
  # encodes those that prefill reaches.
  def with_images(ids, images)
    return [ids, {}] if images.empty?
    raise ArgumentError, @vision_off || 'images need a server started with --mmproj' unless @images
    raise ArgumentError, 'image markers do not match the images' unless ids.count(Images::TOKEN) == images.size
    pending = {}
    expanded = images.map do |bytes|
      index, tokens = @images.ids(bytes)
      pending[index] = bytes
      tokens
    end
    [ids.flat_map { |id| id == Images::TOKEN ? expanded.shift : id }, pending]
  end

  def with_images_of(prepared, &generation)
    return yield unless @images
    @images.with(prepared.images, &generation)
  end
end
