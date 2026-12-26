#!/usr/bin/env node
/**
 * Headless Chromium + Vulkan/EGL frame renderer for Three.js / HyperFrames comp/ bundles.
 *
 * Key cloud GPU fixes baked in:
 *   - Uses Vulkan or EGL ANGLE flags (never ignores GPU flags on Linux containers).
 *   - Verifies actual WebGL UNMASKED_RENDERER_WEBGL string on startup.
 *   - Fails loudly if Chromium silently fell back to CPU SwiftShader / llvmpipe
 *     unless --allow-swiftshader is explicitly passed.
 *   - Auto-resumes by skipping valid existing PNG frames (signature + IEND check).
 */

import fs from "node:fs";
import http from "node:http";
import { createRequire } from "node:module";
import path from "node:path";

const PNG_SIG = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
const PNG_IEND = Buffer.from("IEND\xaeB`\x82", "binary");
const SOFTWARE_WEBGL_RE = /swiftshader|llvmpipe|software|subzero|microsoft basic render/i;

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".webp": "image/webp",
  ".svg": "image/svg+xml",
  ".ico": "image/x-icon",
  ".glb": "model/gltf-binary",
  ".gltf": "model/gltf+json",
  ".bin": "application/octet-stream",
  ".obj": "text/plain; charset=utf-8",
  ".mtl": "text/plain; charset=utf-8",
  ".hdr": "application/octet-stream",
  ".exr": "application/octet-stream",
  ".woff": "font/woff",
  ".woff2": "font/woff2",
  ".ttf": "font/ttf",
  ".wasm": "application/wasm",
  ".mp3": "audio/mpeg",
  ".wav": "audio/wav",
  ".ogg": "audio/ogg",
  ".mp4": "video/mp4",
  ".webm": "video/webm",
};

function parseArgs(argv) {
  const args = {
    compDir: "",
    outputDir: "frames",
    pattern: "frame_%04d.png",
    width: 1920,
    height: 1080,
    fps: 30,
    frameStart: 1,
    frameEnd: 120,
    frameStep: 1,
    originFrame: null,
    engine: "THREEJS",
    glAngle: "vulkan",
    allowSwiftshader: false,
  };
  const requireVal = (flag, val) => {
    if (val === undefined) throw new Error(`Missing value for ${flag}`);
    return val;
  };
  for (let i = 0; i < argv.length; i++) {
    const k = argv[i];
    if (k === "--comp-dir") args.compDir = path.resolve(requireVal(k, argv[++i]));
    else if (k === "--output-dir") args.outputDir = path.resolve(requireVal(k, argv[++i]));
    else if (k === "--pattern") args.pattern = requireVal(k, argv[++i]);
    else if (k === "--width") args.width = Number(requireVal(k, argv[++i]));
    else if (k === "--height") args.height = Number(requireVal(k, argv[++i]));
    else if (k === "--fps") args.fps = Number(requireVal(k, argv[++i]));
    else if (k === "--frame-start") args.frameStart = Number(requireVal(k, argv[++i]));
    else if (k === "--frame-end") args.frameEnd = Number(requireVal(k, argv[++i]));
    else if (k === "--frame-step") args.frameStep = Number(requireVal(k, argv[++i]));
    else if (k === "--origin-frame") args.originFrame = Number(requireVal(k, argv[++i]));
    else if (k === "--engine") args.engine = requireVal(k, argv[++i]);
    else if (k === "--gl-angle") args.glAngle = String(requireVal(k, argv[++i])).toLowerCase();
    else if (k === "--allow-swiftshader") args.allowSwiftshader = true;
  }
  if (!args.compDir) throw new Error("--comp-dir is required");
  if (!Number.isFinite(args.width) || args.width < 1 || !Number.isFinite(args.height) || args.height < 1) {
    throw new Error(`Invalid dimensions: ${args.width}x${args.height}`);
  }
  if (!Number.isFinite(args.fps) || args.fps <= 0) throw new Error(`Invalid --fps: ${args.fps}`);
  if (!Number.isInteger(args.frameStart) || !Number.isInteger(args.frameEnd) || args.frameEnd < args.frameStart) {
    throw new Error(`Invalid frame range: ${args.frameStart}..${args.frameEnd}`);
  }
  if (!Number.isInteger(args.frameStep) || args.frameStep < 1) {
    throw new Error(`Invalid --frame-step: ${args.frameStep}`);
  }
  if (args.originFrame === null) {
    args.originFrame = args.frameStart;
  } else if (!Number.isInteger(args.originFrame)) {
    throw new Error(`Invalid --origin-frame: ${args.originFrame}`);
  }
  if (args.glAngle !== "vulkan" && args.glAngle !== "egl") {
    throw new Error(`Invalid --gl-angle '${args.glAngle}' (expected 'vulkan' or 'egl')`);
  }
  return args;
}

function formatFrame(pattern, frame) {
  return pattern.replace(/%0?(\d*)d/, (_m, width) => String(frame).padStart(Number(width || 0), "0"));
}

function isValidPng(filePath) {
  try {
    const stat = fs.statSync(filePath);
    if (stat.size < 32) return false;
    const fd = fs.openSync(filePath, "r");
    try {
      const head = Buffer.alloc(24);
      const readHead = fs.readSync(fd, head, 0, 24, 0);
      if (readHead < 24 || !head.subarray(0, 8).equals(PNG_SIG)) return false;
      if (head.readUInt32BE(8) !== 13 || head.subarray(12, 16).toString("ascii") !== "IHDR") return false;
      const tailLen = Math.min(12, stat.size);
      const tail = Buffer.alloc(tailLen);
      fs.readSync(fd, tail, 0, tailLen, stat.size - tailLen);
      return tail.subarray(tail.length - PNG_IEND.length).equals(PNG_IEND);
    } finally {
      fs.closeSync(fd);
    }
  } catch {
    return false;
  }
}

async function loadPlaywright(compDir) {
  try {
    return await import("playwright");
  } catch {
    // Fall back to resolving playwright from caller CWD or compDir when pip-installed in site-packages.
    const candidates = [
      path.join(process.cwd(), "package.json"),
      path.join(compDir, "package.json"),
    ];
    for (const anchor of candidates) {
      try {
        const req = createRequire(anchor);
        return req("playwright");
      } catch {
        // Keep checking fallback locations.
      }
    }
    return null;
  }
}

function startStaticServer(rootDir) {
  const safeRoot = path.resolve(rootDir);
  return new Promise((resolve, reject) => {
    const server = http.createServer((req, res) => {
      const rawUrl = (req.url || "/").split("?")[0].split("#")[0];
      let rel;
      try {
        rel = rawUrl === "/" ? "/index.html" : decodeURIComponent(rawUrl);
      } catch {
        res.writeHead(400);
        res.end("Bad request: malformed URI");
        return;
      }
      if (rel.includes("\0") || rel.includes("\\")) {
        res.writeHead(400);
        res.end("Bad request");
        return;
      }
      const normalized = rel.startsWith("/") ? rel : "/" + rel;
      const fullPath = path.resolve(safeRoot, "." + normalized);
      const relCheck = path.relative(safeRoot, fullPath);
      if (relCheck.startsWith("..") || path.isAbsolute(relCheck)) {
        res.writeHead(403);
        res.end("Forbidden");
        return;
      }
      let stat;
      try {
        stat = fs.statSync(fullPath);
      } catch {
        res.writeHead(404);
        res.end("Not found");
        return;
      }
      if (stat.isDirectory()) {
        res.writeHead(404);
        res.end("Not found");
        return;
      }
      const ext = path.extname(fullPath).toLowerCase();
      res.writeHead(200, { "Content-Type": MIME[ext] || "application/octet-stream" });
      if (req.method === "HEAD") {
        res.end();
        return;
      }
      const stream = fs.createReadStream(fullPath);
      stream.on("error", () => {
        if (!res.headersSent) res.writeHead(500);
        res.end("Read error");
      });
      stream.pipe(res);
    });
    server.on("error", reject);
    server.listen(0, "127.0.0.1", () => {
      const addr = server.address();
      resolve({ server, url: `http://127.0.0.1:${addr.port}/` });
    });
  });
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  fs.mkdirSync(args.outputDir, { recursive: true });

  const pw = await loadPlaywright(args.compDir);
  if (!pw || !pw.chromium) {
    console.error(
      "Playwright is not installed. Run:\n  npm install --no-save playwright && npx playwright install chromium"
    );
    process.exitCode = 2;
    return;
  }
  const { chromium } = pw;

  const launchArgs = [
    "--no-sandbox",
    "--disable-setuid-sandbox",
    "--disable-dev-shm-usage",
    "--use-gl=angle",
    `--use-angle=${args.glAngle === "egl" ? "egl" : "vulkan"}`,
    "--enable-webgl",
    "--ignore-gpu-blocklist",
  ];
  if (args.glAngle !== "egl") {
    launchArgs.push("--enable-features=Vulkan");
  }
  if (args.allowSwiftshader) {
    launchArgs.push("--enable-unsafe-swiftshader");
  }

  const { server, url } = await startStaticServer(args.compDir);
  let browser;
  try {
    browser = await chromium.launch({ headless: true, args: launchArgs });
    const page = await browser.newPage({
      viewport: { width: args.width, height: args.height },
      deviceScaleFactor: 1,
    });
    page.setDefaultTimeout(60000);
    page.on("pageerror", (err) => console.error("[pageerror]", err.message));
    page.on("console", (msg) => {
      if (msg.type() === "error") console.error("[console.error]", msg.text());
    });
    try {
      await page.goto(url, { waitUntil: "networkidle", timeout: 30000 });
    } catch {
      console.warn("[cloudrenderkit-threejs] WARNING: networkidle timed out; continuing after load state check.");
      const readyState = await page.evaluate(() => document.readyState).catch(() => "loading");
      if (readyState === "loading") {
        await page.goto(url, { waitUntil: "load", timeout: 60000 });
      }
    }
    await page
      .evaluate(() =>
        Promise.race([
          document.fonts ? document.fonts.ready : Promise.resolve(),
          new Promise((r) => setTimeout(r, 5000)),
        ])
      )
      .catch(() => {});

    // GPU sanity gate: verify Chromium actually grabbed hardware WebGL (not SwiftShader)
    const webglInfo = await page.evaluate(() => {
      const canvas = document.createElement("canvas");
      const gl = canvas.getContext("webgl2") || canvas.getContext("webgl");
      if (!gl) return { ok: false, vendor: "", renderer: "NO_WEBGL" };
      const ext = gl.getExtension("WEBGL_debug_renderer_info");
      const info = {
        ok: true,
        vendor: ext ? gl.getParameter(ext.UNMASKED_VENDOR_WEBGL) : gl.getParameter(gl.VENDOR),
        renderer: ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER),
      };
      const lose = gl.getExtension("WEBGL_lose_context");
      if (lose) lose.loseContext();
      return info;
    });
    console.log(`[cloudrenderkit-threejs] WebGL vendor="${webglInfo.vendor}" renderer="${webglInfo.renderer}"`);
    if (!webglInfo.ok || SOFTWARE_WEBGL_RE.test(String(webglInfo.renderer))) {
      const msg =
        `GPU sanity gate FAILED: Chromium WebGL resolved to software renderer "${webglInfo.renderer}". ` +
        "Install Linux Vulkan/EGL libs (vulkan-tools libvulkan1 mesa-vulkan-drivers libegl1 libgl1 libgbm1), " +
        "export __GLX_VENDOR_LIBRARY_NAME=nvidia __NV_PRIME_RENDER_OFFLOAD=1, " +
        "or pass --allow-swiftshader to intentionally render on CPU.";
      if (!args.allowSwiftshader) {
        console.error("[cloudrenderkit-threejs] FATAL:", msg);
        process.exitCode = 3;
        return;
      }
      console.warn("[cloudrenderkit-threejs] WARNING:", msg);
    }

    const frames = [];
    for (let frame = args.frameStart; frame <= args.frameEnd; frame += args.frameStep) {
      frames.push(frame);
    }
    const lastFrame = frames[frames.length - 1];
    let rendered = 0;
    let skipped = 0;
    for (const frame of frames) {
      const outPath = path.join(args.outputDir, formatFrame(args.pattern, frame));
      if (isValidPng(outPath)) {
        skipped++;
        continue;
      }
      const timeSec = (frame - args.originFrame) / args.fps;
      await page.evaluate(
        async ({ f, t, fps }) => {
          if (typeof window.__cloudrenderkitSetFrame === "function") {
            await window.__cloudrenderkitSetFrame(f, t, fps);
          } else if (typeof window.__renderFrame === "function") {
            await window.__renderFrame(f, t);
          } else if (window.hyperframes && typeof window.hyperframes.seek === "function") {
            await window.hyperframes.seek(t);
          } else {
            await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
          }
        },
        { f: frame, t: timeSec, fps: args.fps }
      );
      await page.screenshot({ path: outPath, type: "png", animations: "allow" });
      rendered++;
      if (rendered % 10 === 0 || frame === lastFrame) {
        console.log(`[cloudrenderkit-threejs] frame=${frame} rendered=${rendered} skipped=${skipped}`);
      }
    }
    console.log(`[cloudrenderkit-threejs] complete: rendered=${rendered} skipped=${skipped}`);
  } finally {
    if (browser) await browser.close().catch(() => {});
    server.close();
  }
}

main().catch((err) => {
  console.error("[cloudrenderkit-threejs] fatal:", err);
  process.exitCode = 1;
});
