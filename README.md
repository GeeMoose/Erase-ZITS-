# ZITS Inpainting Service

A streamlined image inpainting service using ZITS++ model for local object removal.

## Quick Start

```bash
# Start the server
python main.py start --device cuda --port 8080

# Or use CPU
python main.py start --device cpu --port 8080
```

## API

- `POST /api/v1/inpaint` - Inpaint image with mask
- `GET /api/v1/server-config` - Get server configuration
- `GET /api/v1/model` - Get current model info

## Requirements

- Python 3.8+
- PyTorch 2.0+
- CUDA (optional, for GPU acceleration)

## Install

```bash
pip install -r requirements.txt
```
