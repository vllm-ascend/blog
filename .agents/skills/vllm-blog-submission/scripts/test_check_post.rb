# frozen_string_literal: true
# Standalone regression cases. No network, npm dependencies or real checkout.
require "tmpdir"
require "open3"
require "rbconfig"

checker = File.join(__dir__, "check_post.rb")
Dir.mktmpdir do |root|
  Dir.chdir(root) do
    Dir.mkdir("_posts")
    Dir.mkdir("assets")
    %w[cover.png cover.bmp].each { |name| File.write("assets/#{name}", "fixture") }
    post = <<~POST
      ---
      layout: post
      title: Test
      author: Team
      tags: [test]
      summary: Brief
      image: /assets/cover.png
      ---
    POST
    cases = [
      [post, 0, "0 review items"],
      [post.sub("Brief", "x" * 240), 0, "SUMMARY 240"],
      [post.sub("Brief", "x" * 241), 1, "overlong"],
      [post.sub("cover.png", "cover.bmp"), 1, "Unsupported hero"],
      [post.sub("cover.png", "Cover.png"), 1, "wrong case"],
      [post.sub("cover.png", "../assets/cover.png"), 1, "invalid path"],
      [post.sub("title:", "title: Old\ntitle:"), 1, "Duplicate metadata"],
      [post.sub("title:", "date: 2026-12-25\ntitle:"), 0, "Check explicit date"],
      [post.sub("title:", "social_image: /assets/missing.png\ntitle:"), 1, "missing.png"],
      [post + '<iframe title="Diagram" src="/assets/missing.html"></iframe>', 1, "missing.html"],
      [post + "~~~html\n<iframe src='/assets/example.html'></iframe>\n~~~~\n", 0, "0 errors"],
      [post + "![test](/assets/missing.png?ver=1)", 1, "missing.png"],
      [post + "![rel](assets/cover.png)", 1, "non-/assets/ path"],
      [post + "<!-- ![old](/assets/missing.png) -->\n", 0, "0 errors"],
      [post + "Two years ago", 0, "time-sensitive"],
      [post + "[docs](https://example.org/latest/)", 0, "0 review items"],
      [post, 0, "Filename differs", "2026-12-22"],
      [post, 1, "Invalid calendar date", "2026-02-29"]
    ]
    cases.each_with_index do |(body, code, expected, date), i|
      path = "_posts/#{date || '2026-12-23'}-example.md"
      File.write(path, body)
      out, status = Open3.capture2e(RbConfig.ruby, checker, path, "--planned", "2026-12-23")
      abort "Case #{i+1}: expected #{code}, #{expected.inspect}, got #{out}" unless
        status.exitstatus == code && out.include?(expected)
    end
    puts "#{cases.size} checks passed"
  end
end
