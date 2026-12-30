# frozen_string_literal: true
# Read one checkout. Network access only with --pr, to the blog repo and its preview.
require "yaml"
require "date"
require "json"
require "open3"
require "optparse"
require "pathname"

opts = {}
parser = OptionParser.new do |o|
  o.banner = "ruby check_post.rb _posts/YYYY-MM-DD-slug.md [--planned YYYY-MM-DD] [--pr N]"
  o.on("--planned DATE") do |v|
    abort "Use YYYY-MM-DD for --planned" unless v.match?(/\A\d{4}-\d{2}-\d{2}\z/)
    opts[:planned] = Date.iso8601(v) rescue abort("Invalid planned date")
  end
  o.on("--pr N", Integer) { |v| opts[:pr] = v }
end
parser.parse!
abort parser.to_s unless ARGV.size == 1 && (!opts[:pr] || opts[:pr].positive?)
file = Pathname(ARGV.first).expand_path
root = file.parent.parent
name = file.basename.to_s
abort "Expected a regular post in _posts/" unless file.parent.basename.to_s == "_posts" &&
  file.file? && !file.symlink? && !file.parent.symlink?
abort "Invalid filename" unless name.match?(/\A\d{4}-\d{2}-\d{2}-.+\.md\z/)
day = Date.iso8601(name[0, 10]) rescue abort("Invalid calendar date")
src = file.read(encoding: "UTF-8")
match = src.match(/\A---[ \t]*\r?\n(.*?)^---[ \t]*\r?\n/m)
abort "Missing YAML front matter" unless match
begin
  meta = YAML.safe_load(match[1], permitted_classes: [Date, Time], aliases: false)
  abort "Expected YAML mapping" unless meta.is_a?(Hash)
  keys = YAML.parse(match[1]).root.children.each_slice(2).map { |k, _| k.value }
  abort "Duplicate metadata keys" if keys.uniq.size != keys.size
rescue Psych::Exception => e
  abort "YAML needs manual review (#{e.class}, aliases unsupported)"
end
errors, review, assets = [], [], []
puts "POST #{name} | filename=#{day} | date=#{meta.fetch('date', '(absent)')} | planned=#{opts[:planned] || '(unknown)'}"
review << "Confirm publication date before release. Do not infer it from push time." unless opts[:planned]
review << "Filename differs from planned date. Check shared URLs before renaming." if opts[:planned] && day != opts[:planned]
if meta.key?("date")
  d = meta["date"].to_s
  review << "Check explicit date against filename, timezone, rendered date and feed." unless d == day.to_s
end
review << "Verify visibility in the actual site. Do not rely on draft flags." if meta.key?("draft") || meta.key?("published")
%w[title author tags].each { |k| review << "Confirm #{k}" if meta[k].to_s.strip.empty? || meta[k] == [] }
review << "Check layout" unless meta["layout"] == "post"
n = meta["summary"].to_s.strip.size
puts "SUMMARY #{n}/240"
errors << "Missing or overlong summary" unless n.between?(1,240)
hero = meta["image"].to_s.split(/[?#]/).first.to_s
errors << "Hero image must use /assets/" unless hero.start_with?("/assets/")
unless %w[.avif .gif .jpeg .jpg .png .svg .webp].include?(File.extname(hero).downcase)
  errors << "Unsupported hero extension. Compare with the current repository checker."
end
%w[image social_image].each { |k| assets << [k, meta[k].to_s] if meta.key?(k) }
header_lines = match[0].count("\n")
html_lines = []
fence = nil
in_comment = false
src.each_line.with_index(1) do |raw_line,i|
  if fence
    fence = nil if raw_line.strip.match?(/\A#{Regexp.escape(fence[0])}{#{fence.size},}\z/)
    next
  end
  if !in_comment && (f = raw_line[/\A {0,3}(`{3,}|~{3,})/, 1])
    fence = f
    next
  end
  line = raw_line.dup
  if in_comment
    next unless line.sub!(/\A.*?-->/, "")
    in_comment = false
  end
  line.gsub!(/<!--.*?-->/, "")
  in_comment = true if line.sub!(/<!--.*\z/, "")
  html_lines << line if i > header_lines
  review << "L#{i} placeholder" if line.match?(/\b(TODO|TBD|FIXME)\b/)
  prose = line.gsub(%r{https?://[^\s)]+}, "")
  review << "L#{i} check time-sensitive wording and version" if prose.match?(/\b(today|latest|currently|now|next[- ]gen(?:eration)?|years? ago|months? ago|as of)\b/i)
  line.scan(/!\[([^\]]*)\]\(<?([^\s)>]+)/) do |alt,url|
    review << "L#{i} missing alt" if alt.strip.empty?
    assets << ["L#{i} image",url]
  end
end
html_lines.join.scan(/<(img|iframe)\b([^>]*)>/im) do |kind, attrs|
  url = attrs[/\bsrc\s*=\s*["']([^"']+)["']/i,1]
  attr = kind.downcase == "img" ? "alt" : "title"
  review << "#{kind}: check #{attr}" unless attrs.match?(/\b#{attr}\s*=\s*["'][^"']+["']/i)
  url ? assets << [kind,url] : review << "#{kind}: check src"
end
assets.group_by(&:last).each do |url, refs|
  label = refs.map(&:first).join(", ")
  unless url.start_with?("/assets/")
    if url.match?(%r{\A(?:https?:|data:)}i)
      review << "#{label}: inspect external or nonstandard asset separately"
    else
      errors << "#{label}: relative or non-/assets/ path in Jekyll post: #{url}"
    end
    next
  end
  rel = url.split(/[?#]/).first.delete_prefix("/")
  current = root
  ok = rel.split("/").all? do |part|
    next false if [".","..",""].include?(part) || !current.directory? || !current.entries.map(&:to_s).include?(part)
    current = current.join(part)
    !current.symlink?
  end
  errors << "#{label}: missing, wrong case, link or invalid path: #{rel}" unless ok && current.file?
  puts "INSPECT #{label} → #{rel} (visual content unverified)"
end

def read_cmd(*args)
  out, _, result = Open3.capture3(*args)
  raise "#{args.first} unavailable or failed" unless result.success?
  out.strip
end

if opts[:pr]
  begin
    number = opts[:pr]
    repo = "vllm-project/vllm-project.github.io"
    pr = JSON.parse(read_cmd("gh","api","--hostname","github.com","repos/#{repo}/pulls/#{number}"))
    head = pr.dig("head","sha")
    puts "PR ##{number} #{pr['state']} draft=#{pr['draft']} base=#{pr.dig('base','sha')} head=#{head}"
    git = ["git","-C",root.to_s]
    review << "Local HEAD differs from PR. Do not attribute local checks to this PR." unless read_cmd(*git,"rev-parse","HEAD") == head
    review << "Local changes present. Results apply to worktree." unless read_cmd(*git,"status","--porcelain","-uall").empty?
    tracked = read_cmd(*git,"ls-files","-z").split("\0")
    (["_posts/#{name}"] + assets.map(&:last).grep(%r{\A/assets/}).map { |a| a[1..-1].split(/[?#]/).first }).uniq.each do |rel|
      review << "Not tracked in index: #{rel}" unless tracked.include?(rel)
    end
    if pr["state"] == "open"
      host = "https://vllm-website-git-blog-preview-pr-#{number}-vllm-project.vercel.app"
      live = read_cmd("curl","-q","--proto","=https","-fsS","--max-time","20","#{host}/blog-preview.txt?t=#{Time.now.to_i}")
      if live == head
        puts "PREVIEW marker matches. Verify page and assets: #{host}/blog/#{name.delete_suffix('.md').downcase}"
      else
        review << "Preview marker differs from PR. Do not reuse this preview."
      end
    else
      review << "PR is #{pr['state']}; preview may be cleaned up. Verify formal page if merged."
    end
  rescue StandardError => e
    review << "PR/preview comparison incomplete (#{e.class}). Verify manually."
  end
end
review.each { |m| puts "REVIEW #{m}" }
errors.each { |m| puts "ERROR #{m}" }
puts "Static only: #{errors.size} errors, #{review.size} review items. No publication decision."
exit(errors.empty? ? 0 : 1)
