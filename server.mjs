import http from 'node:http';
import { createReadStream } from 'node:fs';
import { stat, realpath } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.join(path.dirname(fileURLToPath(import.meta.url)), 'web');
const types = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.css': 'text/css; charset=utf-8', '.json': 'application/json', '.webm': 'video/webm', '.mp4': 'video/mp4', '.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.webp': 'image/webp', '.svg': 'image/svg+xml', '.md': 'text/plain; charset=utf-8' };

export function createServer(directory = root) {
  return http.createServer(async (req, res) => {
    try {
      const name = decodeURIComponent(new URL(req.url, 'http://localhost').pathname);
      const requested = path.resolve(directory, `.${name === '/' ? '/index.html' : name}`);
      const resolved = await realpath(requested);
      if (!resolved.startsWith(`${path.resolve(directory)}${path.sep}`)) {
        res.writeHead(403).end('Forbidden'); return;
      }
      const info = await stat(resolved);
      if (!info.isFile()) { res.writeHead(404).end('Not found'); return; }
      const headers = {
        'Content-Type': types[path.extname(resolved)] || 'application/octet-stream',
        'Accept-Ranges': 'bytes', 'Cache-Control': 'no-cache',
        'X-Content-Type-Options': 'nosniff', 'Cross-Origin-Resource-Policy': 'same-origin',
      };
      let start = 0; let end = info.size - 1; let status = 200;
      if (req.headers.range) {
        const match = /^bytes=(\d*)-(\d*)$/.exec(req.headers.range);
        if (!match || (!match[1] && !match[2])) {
          res.writeHead(416, { 'Content-Range': `bytes */${info.size}` }).end(); return;
        }
        if (match[1]) { start = Number(match[1]); end = match[2] ? Math.min(Number(match[2]), end) : end; }
        else start = Math.max(0, info.size - Number(match[2]));
        if (start > end || start >= info.size) {
          res.writeHead(416, { 'Content-Range': `bytes */${info.size}` }).end(); return;
        }
        status = 206; headers['Content-Range'] = `bytes ${start}-${end}/${info.size}`;
      }
      headers['Content-Length'] = end - start + 1;
      res.writeHead(status, headers);
      if (req.method === 'HEAD' || info.size === 0) { res.end(); return; }
      const stream = createReadStream(resolved, { start, end });
      stream.on('error', () => res.destroy());
      res.on('close', () => stream.destroy()); stream.pipe(res);
    } catch (error) {
      res.writeHead(error.code === 'ENOENT' ? 404 : 400).end('Unable to serve file');
    }
  });
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const port = Number(process.env.PORT || 4173);
  createServer().listen(port, '127.0.0.1', () => console.log(`Grounded is running at http://localhost:${port}`));
}
