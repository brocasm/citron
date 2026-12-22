ext = 'ext/citri/engine/qwen4/rx7900xtx'

Gem::Specification.new do |s|
  s.name = 'citri-qwen4-rx7900xtx'
  s.version = '0.1.4'
  s.summary = 'Citri engine for Qwen4-35B-A3B on the Radeon RX 7900 XTX (Vulkan, RDNA3)'
  s.description = 'Installing builds the engine: it fetches the pinned llama.cpp and Qwen4 LangFix commits and needs ' \
                  'Git with Git LFS, CMake, C and C++ compilers with OpenMP, Vulkan headers and loader, glslc, SPIR-V Tools and unzip.'
  s.authors = ['Kazuho Oku']
  s.license = 'MIT'
  s.homepage = 'https://github.com/kazuho/citri-qwen4-rx7900xtx'
  s.metadata = {'source_code_uri' => 'https://github.com/kazuho/citri-qwen4-rx7900xtx'}
  s.required_ruby_version = '>= 3.2'
  raise "Run rake gem to pin the submodules in #{ext}/submodules.pin" unless File.file?("#{ext}/submodules.pin")
  s.files = Dir['lib/**/*.rb', "#{ext}/**/*", 'shaders/**/*', 'src/**/*', 'Rakefile', 'LICENSE', 'README.md']
  s.extensions = ["#{ext}/extconf.rb"]
  s.add_dependency 'citri', '~> 0.1', '>= 0.1.4'
  # gem install runs rake compile.
  s.add_dependency 'rake', '~> 13.0'
end
