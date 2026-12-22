require_relative 'base'
require_relative 'compute'

class Citri::Engine::Qwen4::RX7900XTX
  # The verifier groups' K/V caches in device memory of their own, bound
  # sparsely in each arena (Graph#kv_ranges), so that it can be freed while
  # the image encoder needs the room and given back afterwards. Freeing
  # loses the contents: the prompt cache saves the session's K/V first, as
  # parking does, and restores it.
  class KVRegion
    attr_reader :bytes

    def initialize(graphs) = @graphs = graphs

    def released? = @released

    # Before graph's upload: binds its K/V ranges to the region.
    def place(graph, ctx, lifetime)
      raise ArgumentError, 'a K/V region needs a lifetime' unless lifetime
      layout(ctx, lifetime) unless @region
      offset, ranges = @placements[graph]
      return unless ranges
      Compute.check(Compute.place_in_region(ctx, @region, offset, ranges.flatten.pack('Q*')))
    end

    def release
      Compute.check(Compute.release_region(@region))
      @released = true
    end

    def acquire
      Compute.check(Compute.acquire_region(@region))
      @released = false
    end

    private

    def layout(ctx, lifetime)
      page = Compute.region_alignment(ctx)
      raise 'the GPU cannot bind memory sparsely' if page.zero?
      @placements = {}
      at = 0
      @graphs.each do |g|
        ranges = g.kv_ranges.map { |first, words| [first*4, words*4] }
        next if ranges.empty?
        raise 'K/V ranges are not page-aligned' unless ranges.flatten.all? { |n| (n % page).zero? }
        @placements[g] = [at, ranges]
        at += ranges.sum(&:last)
      end
      @bytes = at
      region = @region = Compute.create_region(ctx, at)
      lifetime.defer { Compute.free_region(region) }
    end
  end

  # amdgpu's count of the VRAM in use on the GPU at a PCI address, which
  # drops some time after memory is freed: before memory goes to another
  # user, wait until the count shows the freeing.
  class VRAMCounter
    # What the count may stay above the expected value by (the driver's
    # and other processes' allocations meanwhile).
    SLACK = 64 * 2**20
    TIMEOUT = 2.0
    attr_reader :address

    def initialize(address)
      @address = address
      path = "/sys/bus/pci/devices/#{address}/mem_info_vram_used"
      @path = path if address && File.readable?(path)
    end

    def used = @path ? File.read(@path).to_i : 0

    # Waits until the block accepts the count, or TIMEOUT.
    def wait
      return unless @path
      deadline = Process.clock_gettime(Process::CLOCK_MONOTONIC) + TIMEOUT
      until yield(used)
        if Process.clock_gettime(Process::CLOCK_MONOTONIC) > deadline
          warn 'warning: freed GPU memory has not come back yet'
          return
        end
        sleep 0.005
      end
    end
  end
end
