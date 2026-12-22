require_relative 'base'
require_relative 'core'
require_relative 'generation'

class Citri::Engine::Qwen4::RX7900XTX
  # The Qwen4 verifier as the resident sequence, with the DFlash2 drafter's
  # sliding window when there is one. Sessions, parking and checkpoints are
  # the core's.
  class PromptCache < Citri::PromptCache
    def initialize(model, vocab, capacity, draft: nil, looped: nil, langfix: false, gpu_index: nil, sessions: 4, ram_mib: 1024,
                   storage: :ram, images: nil)
      super(capacity, sessions: sessions, ram_mib: ram_mib, storage: storage)
      @images = images
      @looped = Weights.loop_adapter(looped) if looped
      @langfix = langfix
      @model, @vocab, @draft, @gpu_index = model, vocab, draft, gpu_index
    end

    # Allocates the device state of requests with these sampling settings,
    # so that a context the card cannot hold fails before the first request.
    def allocate(sampling) = bind(prepare_sampling(sampling, []), 0)

    # The VRAM that the image encoder could have.
    def room_for_images = Compute.vram_available(@gpu_index)

    # Without images (when the image encoder cannot fit).
    def disable_images
      @images = nil
      @target.images = nil if @target
    end

    private

    def prepare_sampling(sampling, ids) = sampling.for_generation(@vocab, ids)
    def begin_prompt
      @drafter&.flush_injection
      @encode_images = !!@images
    end

    def release_device
      @lifetime&.close
      @lifetime = nil
    end

    def bind(sampling,_prompt_tokens)
      # Record the long-prompt schedules once; the same graphs accept short tails.
      batch = Qwen4.prefill_batch(looped: @looped)
      candidates = sampling.greedy_throughout? ? 1 : sampling.top_k
      key = [batch,candidates,sampling.presence_penalty,sampling.repetition_penalty]
      return if key == @configuration
      park(@session_limit) if @target
      # The new graphs allocate their memory anew, so the encoder gives it up.
      @images&.close_gpu
      release_graph
      @lifetime = Compute::Lifetime.new
      draft = DraftGraph.new(@draft,8,target:@model) if @draft
      Qwen4Verifier.open(@model,@capacity,gpu_index:@gpu_index,langfix:@langfix,candidates:candidates,sampling:sampling,
                         taps:draft ? draft.taps : [],batch:batch,ordinary:!draft,looped:@looped,device_features:true,
                         lifetime:@lifetime) do |target|
        @target = target
        target.images = @images if @images
        draft&.run(buffers:target.draft_buffers,lifetime:@lifetime) { |handle| @drafter = handle }
      end
      @configuration = key
      if @images
        @images.gpu_address = Compute.pci_address(@target.context)
        @images.gate = method(:make_room)
      end
    end

    # Before the image encoder opens on the GPU (Images#gate): refuses the
    # image when bytes of VRAM are not free.
    def make_room(bytes)
      available = Compute.vram_available(@gpu_index)
      return if available >= bytes
      message = "GPU memory is full: an image needs #{bytes / 2**20} MiB and #{available / 2**20} MiB are free"
      warn "error: refusing an image: #{message}"
      raise ArgumentError, message
    end

    # Prefills ids[pos...stop], injecting the drafter's features.
    def prefill_segment(ids, pos, stop, timings)
      # The images prefill will reach, encoded before it starts. Encoding is
      # neither prefill nor decode.
      if @encode_images
        @encode_images = false
        timings ? timings.excluded { @images.encode(ids, pos) } : @images.encode(ids, pos)
      end
      if @drafter && stop-pos > 2048
        # Everything before this suffix falls out of the drafter's sliding window.
        @drafter.rewind(nil)
      end
      @target.prefill(ids.slice(pos,stop-pos)) do |first,n|
        begin
          timings&.advance_prompt(n)
        rescue Cancelled
          # The drafter may have skipped the prefix of this batch in
          # anticipation of a sliding window that will never arrive.
          if @drafter
            @target.rewind(0,nil)
            @drafter.rewind(nil)
            self.checkpoints = {}
          end
          raise
        end
        next unless @drafter
        offset = [stop-2048-first,0].max
        retained = [n-2048,0].max
        (offset...n).step(32) do |i|
          @drafter.inject(first+i,[32,n-i].min,source_row:i-retained)
        end
      end
    end

    # Steps the last prompt token and decodes up to limit tokens.
    def decode(ids, boundary, limit, sampling, seed, timings, &emit)
      rng = Random.new(seed)
      @target.langfix_phase = LangFixPhase.new(@vocab,ids) if @langfix
      row = @target.step(ids.last)
      token = sampling.sample(row,rng)
      @drafter&.inject(boundary,1,defer:true)
      timings&.finish_prompt
      if @drafter
        adaptive = DFlash2::AdaptiveWindow.new if sampling.greedy_throughout?
        _,_,drafted,accepted, = DFlash2.decode(@target,@drafter,@vocab,token,limit,@capacity,8,sampling,rng,
                                               Random.new(seed ^ 0x85ebca6b),0.35,adaptive,&emit)
        timings&.record_drafts(drafted,accepted)
      else
        limit.times do |i|
          break if Vocab.eog?(@vocab,token)
          yield token
          sampling = sampling.after_token(token)
          token = sampling.sample(@target.step(token),rng) if i+1 < limit
        end
      end
    end
  end
end
