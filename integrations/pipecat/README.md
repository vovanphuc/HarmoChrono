# Pipecat Integration (`HarmoChronoAudioFilter`)

Drop-in local CPU Voice Isolator for [Pipecat](https://github.com/pipecat-ai/pipecat) pipelines — suppresses competing background speech (babble), room reverberation, and street noise **before VAD & STT** with `< 9 ms` per 10 ms frame on CPU (`INT8`).

## Install

```bash
pip install "harmochrono[pipecat,resample]"
```

## Usage

```python
from pipecat.transports.services.daily import DailyParams, DailyTransport
from integrations.pipecat.harmochrono_filter import HarmoChronoAudioFilter

transport = DailyTransport(
    room_url,
    token,
    "Voice Agent",
    DailyParams(
        audio_in_enabled=True,
        audio_in_filter=HarmoChronoAudioFilter(
            model_id="pro",      # or "base" (15.5 MB, 5.68 ms CPU)
            variant="int8",
            threads=4,
        ),
    ),
)
```
