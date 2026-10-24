#!/usr/bin/env node
// Check internal links and images in the built site.
// Usage: node scripts/check-links.mjs [_site] [--baseurl /stat_ml_blog]
// Exits with code 1 when an internal link or image points to a missing file.

import fs from "node:fs";
import path from "node:path";

const args = process.argv.slice(2);
let siteDir = "_site";
let baseurl = process.env.SITE_BASEURL || "";

for (let i = 0; i < args.length; i++) {
  if (args[i] === "--baseurl") {
    baseurl = args[++i] || "";
  } else if (!args[i].startsWith("--")) {
    siteDir = args[i];
  }
}

if (!fs.existsSync(siteDir)) {
  console.error(`Site folder not found: ${siteDir}`);
  process.exit(2);
}

if (!baseurl) {
  // Read baseurl from _config.yml when set.
  const configPath = path.join(process.cwd(), "_config.yml");
  if (fs.existsSync(configPath)) {
    const config = fs.readFileSync(configPath, "utf8");
    const match = config.match(/^\s*baseurl:\s*["']?([^"'\r\n#]*)["']?/m);
    if (match) baseurl = match[1].trim();
  }
}
if (!baseurl && process.env.GITHUB_REPOSITORY) {
  // GitHub Pages project sites are served at /<repo>.
  const repo = process.env.GITHUB_REPOSITORY.split("/")[1];
  baseurl = `/${repo}`;
}
if (!baseurl || baseurl === "/") {
  baseurl = "";
} else {
  baseurl = "/" + baseurl.replace(/^\/+|\/+$/g, "");
}

const siteRoot = path.resolve(siteDir);

function walk(dir, files = []) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) walk(full, files);
    else if (entry.name.endsWith(".html")) files.push(full);
  }
  return files;
}

function decodeEntities(value) {
  return value
    .replace(/&amp;/g, "&")
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">");
}

function isLocalUrl(raw) {
  if (!raw) return false;
  if (raw.startsWith("#")) return false;
  if (/^(mailto:|tel:|javascript:|data:|blob:|about:)/i.test(raw)) return false;
  if (/^[a-z][a-z0-9+.-]*:/i.test(raw)) return false; // http:, https:, etc.
  if (raw.startsWith("//")) return false; // protocol-relative, other host
  return true;
}

function targetFor(urlPath) {
  // urlPath is a decoded pathname from the site root, with baseurl included.
  if (baseurl) {
    if (urlPath !== baseurl && !urlPath.startsWith(baseurl + "/")) {
      return { error: `missing baseurl ${baseurl}` };
    }
    urlPath = urlPath.slice(baseurl.length) || "/";
  }
  const rel = urlPath.replace(/^\/+/, "");
  const candidate = path.resolve(siteRoot, rel);
  if (candidate !== siteRoot && !candidate.startsWith(siteRoot + path.sep)) {
    return { error: "path escapes site folder" };
  }
  if (fs.existsSync(candidate)) {
    if (fs.statSync(candidate).isDirectory()) {
      if (fs.existsSync(path.join(candidate, "index.html"))) return { ok: true };
    } else {
      return { ok: true };
    }
  }
  return { error: "target not found" };
}

const pages = walk(siteRoot);
const problems = [];
let checked = 0;

for (const file of pages) {
  const relFile = path.relative(siteRoot, file).split(path.sep).join("/");
  const html = fs.readFileSync(file, "utf8");
  const pageUrl = baseurl + "/" + relFile;
  const attrPattern = /\b(?:href|src)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+))/gi;
  let match;

  while ((match = attrPattern.exec(html)) !== null) {
    let url = decodeEntities((match[1] ?? match[2] ?? match[3] ?? "").trim());
    if (!isLocalUrl(url)) continue;
    if (/\{\{|\{%/.test(url)) {
      problems.push(`${relFile}: unresolved template in "${url}"`);
      continue;
    }

    const clean = url.split("#")[0].split("?")[0];
    if (!clean) continue;

    let urlPath;
    try {
      const resolved = new URL(clean, "https://site.invalid" + pageUrl);
      urlPath = decodeURIComponent(resolved.pathname);
    } catch {
      problems.push(`${relFile}: invalid URL "${url}"`);
      continue;
    }
    if (!urlPath.startsWith("/")) urlPath = "/" + urlPath;

    checked++;
    const result = targetFor(urlPath);
    if (result.error) problems.push(`${relFile}: "${url}" -> ${result.error}`);
  }
}

if (problems.length > 0) {
  console.error(`Broken internal links or images: ${problems.length}`);
  for (const problem of problems) console.error(`  ${problem}`);
  console.error(`Checked ${checked} links in ${pages.length} HTML pages (baseurl: ${baseurl || "/"}).`);
  process.exit(1);
}

console.log(`OK: checked ${checked} internal links and images in ${pages.length} HTML pages (baseurl: ${baseurl || "/"}).`);
