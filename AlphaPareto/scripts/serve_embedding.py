"""Serve a cached Qwen embedding model via AlphaPareto's local HTTP interface."""
import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import math
from pathlib import Path

from sentence_transformers import SentenceTransformer


def serve(model_path, device, port, ready_file):
    encoder = SentenceTransformer(str(model_path), device=device,
                                  model_kwargs={'torch_dtype': 'auto'},
                                  tokenizer_kwargs={'padding_side': 'left'})

    class Handler(BaseHTTPRequestHandler):
        def send_json(self, status, payload):
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if self.path != '/api/embeddings':
                self.send_json(404, {'error': 'Unknown endpoint'})
                return
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 262144:
                    raise ValueError('Invalid body length')
                request = json.loads(self.rfile.read(size))
                prompt = request['prompt']
                if request['model'] != 'qwen-embed:4b' or not isinstance(prompt, str) or not prompt:
                    raise ValueError('Expected Qwen 4B and a nonempty prompt')
            except (ValueError, TypeError, KeyError):
                self.send_json(400, {'error': 'Invalid embedding request'})
                return
            try:
                vector = encoder.encode(prompt).tolist()
                if len(vector) != 2560 or not all(map(math.isfinite, vector)):
                    raise ValueError('Invalid embedding vector')
            except Exception as exc:
                print(f'Embedding failed: {type(exc).__name__}', flush=True)
                self.send_json(500, {'error': 'Embedding failed'})
                return
            self.send_json(200, {'embedding': vector})

    with HTTPServer(('127.0.0.1', port), Handler) as server:
        endpoint = f'http://127.0.0.1:{server.server_port}/api/embeddings'
        temporary = ready_file.with_suffix('.tmp')
        temporary.write_text(endpoint + '\n')
        temporary.replace(ready_file)
        print(f'Embedding ready: {endpoint}', flush=True)
        server.serve_forever()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--port', type=int, default=0)
    parser.add_argument('--ready-file', type=Path, required=True)
    args = parser.parse_args()
    if not (args.model_path / 'modules.json').is_file():
        parser.error('--model-path must point to a cached SentenceTransformer model')
    serve(args.model_path.resolve(), args.device, args.port, args.ready_file)
