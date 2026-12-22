require 'digest'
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
      @looped_name = looped
      @langfix = langfix
      @model, @vocab, @draft, @gpu_index = model, vocab, draft, gpu_index
    end

    # What a saved session (Citri::PromptCache#save_session) depends on: the
    # model files, by name, size and a digest of their first 4 MiB (the
    # metadata and the tensor layout), the options that change the state's
    # layout, and the state's size.
    def fingerprint
      @files ||= [@model.path, @draft].compact.map do |path|
        "#{File.basename(path)} #{File.size(path)} #{Digest::SHA256.hexdigest(File.binread(path, 4 << 20))}"
      end
      (['Qwen4/RX7900XTX'] + @files + [("looped #{@looped_name}" if @looped), ('langfix' if @langfix)].compact + ["state #{state_bytes}"]).join('; ')
    end

    # Allocates the device state of requests with these sampling settings,
    # so that a context the card cannot hold fails before the first request.
    def allocate(sampling) = bind(prepare_sampling(sampling, []), 0)

    # The VRAM that the image encoder could have, moving the session's K/V out.
    def room_for_images = Compute.vram_available(@gpu_index) + (kv_region && !kv_region.released? ? kv_region.bytes : 0)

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

    def kv_region = @target&.kv_region

    def bind(sampling,_prompt_tokens)
      # Parking and the new graphs need the session's K/V back first.
      restore_text(nil)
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
                         lifetime:@lifetime,kv_region:!!@images) do |target|
        @target = target
        target.images = @images if @images
        draft&.run(buffers:target.draft_buffers,lifetime:@lifetime) { |handle| @drafter = handle }
      end
      @configuration = key
      if @images
        @vram = VRAMCounter.new(Compute.pci_address(@target.context))
        @images.gpu_address = @vram.address
        @images.gate = method(:make_room)
      end
    end

    # Before the image encoder opens on the GPU (Images#gate): leaves bytes of
    # VRAM free, moving the session's K/V to host memory (as parking does) and
    # freeing its region when needed. Refuses the image when it cannot.
    def make_room(bytes)
      available = Compute.vram_available(@gpu_index)
      return if available >= bytes
      region = kv_region
      unless region && !region.released? && available + region.bytes >= bytes
        message = "GPU memory is full: an image needs #{bytes / 2**20} MiB and #{available / 2**20} MiB are free"
        warn "error: refusing an image: #{message}"
        raise ArgumentError, message
      end
      warn "moving the session's K/V out of GPU memory for the image encoder"
      tokens = @target.position
      kv = []
      @target.transfer_kv(tokens, kv) if tokens.positive?
      used = @vram.used
      region.release
      @swapped = [tokens, kv]
      @vram.wait { |now| now <= used - region.bytes + VRAMCounter::SLACK }
      @before_encoder = @vram.used
    end

    # Before the text model runs again: the encoder closes, the K/V region
    # gets memory back and the session's K/V returns to it.
    def restore_text(timings)
      return unless @swapped
      work = lambda do
        @images&.close_gpu
        @vram.wait { |now| now <= @before_encoder + VRAMCounter::SLACK }
        kv_region.acquire
        tokens, kv = @swapped
        @target.transfer_kv(tokens, kv, tokens) if tokens.positive?
        @swapped = nil
        warn "restored the session's K/V"
      end
      timings ? timings.excluded(&work) : work.call
    end

    # Prefills ids[pos...stop], injecting the drafter's features.
    def prefill_segment(ids, pos, stop, timings)
      # The images prefill will reach, encoded before it starts. Encoding is
      # neither prefill nor decode.
      if @encode_images
        @encode_images = false
        timings ? timings.excluded { @images.encode(ids, pos) } : @images.encode(ids, pos)
      end
      restore_text(timings)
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
      restore_text(timings)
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
