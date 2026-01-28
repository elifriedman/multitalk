import asyncio
import base64
import json
import os
import pathlib
import logging
import io
import replicate
import soundfile as sf
from typing import AsyncGenerator, Literal

import gradio as gr
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse
from fastrtc import (
    AdditionalOutputs,
    AsyncStreamHandler,
    Stream,
    get_cloudflare_turn_credentials_async,
    wait_for_item,
)
from gradio.utils import get_space
from pydantic import BaseModel

current_dir = pathlib.Path(__file__).parent

logger = logging.getLogger(__name__)
load_dotenv()


def encode_audio(data: np.ndarray) -> str:
    """Encode Audio data to send to the server"""
    return base64.b64encode(data.tobytes()).decode("UTF-8")

def decode_audio(data: str) -> np.ndarray:
    """Decode Audio data received from the server"""
    return np.frombuffer(base64.b64decode(data), dtype=np.int16)


class Diarizer:
    def __init__(self, sample_rate=16000, buffer_duration=4.0, gap_threshold: float =0.5, sample_duration: float = 3):
        self.sample_rate = sample_rate
        self.buffer_size = int(sample_rate * buffer_duration)
        self.gap_threshold = gap_threshold
        
        self.buffer = np.array([], dtype=np.int16)
        
        # Speaker persistence
        # Map persistent_id -> audio_sample (np.int16)
        self.speaker_registry = {}
        self.next_speaker_id = 1
        self.sample_duration_sec = sample_duration # how much audio to keep per speaker
        
    async def process(self, audio: np.ndarray) -> list[dict]:
        # Ensure we have a flat 1D array
        if audio.ndim > 1:
            audio = audio.squeeze()
            
        # Convert float32 to int16 if needed
        if audio.dtype == np.float32:
            audio = (audio * 32767).astype(np.int16)
            
        # Append audio to buffer
        self.buffer = np.concatenate((self.buffer, audio))
        
        results = []
        # If buffer is full, process
        if len(self.buffer) >= self.buffer_size:
            # Take the chunk
            chunk = self.buffer[:self.buffer_size]
            self.buffer = self.buffer[self.buffer_size:] # Keep overflow
            
            try:
                # Prepare context and chunk
                full_audio, context_info = self._prepare_audio_with_context(chunk)
                
                # Run Replicate
                raw_segments = await asyncio.to_thread(self._run_replicate, full_audio)
                
                # Map segments
                results = self._process_segments(raw_segments, context_info, full_audio)
            
            except Exception as e:
                logger.error(f"Replicate error: {e}")
                
        return results

    def _prepare_audio_with_context(self, chunk: np.ndarray) -> tuple[np.ndarray, list[dict]]:
        """
        Concatenates stored speaker samples with the new chunk.
        Returns:
            full_audio: np.ndarray
            context_info: list of dicts [{'role': 'Speaker 1', 'start': 0.0, 'end': 2.0}, ...] containing expected positions of known speakers.
        """
        context_audio = np.array([], dtype=np.int16)
        context_info = []
        current_time = 0.0
        
        # Sort keys to ensure deterministic order (though dictionary order is preserved in recent python, safer to sort)
        sorted_speakers = sorted(self.speaker_registry.keys())
        
        for spk_id in sorted_speakers:
            sample = self.speaker_registry[spk_id]
            duration = len(sample) / self.sample_rate
            
            context_audio = np.concatenate((context_audio, sample)) if context_audio.size > 0 else sample
            
            context_info.append({
                "role": spk_id,
                "start": current_time,
                "end": current_time + duration
            })
            current_time += duration
            
        full_audio = np.concatenate((context_audio, chunk)) if context_audio.size > 0 else chunk
        return full_audio, context_info

    def _run_replicate(self, audio_data: np.ndarray) -> list[dict]:
        logger.info(f"Sending {len(audio_data)} samples to Replicate")
        
        buffer = io.BytesIO()
        sf.write(buffer, audio_data, self.sample_rate, format="WAV")
        buffer.seek(0)
        
        for i in range(4):
            try:
                output = replicate.run(
                    "victor-upmeet/whisperx-a40-large:1395a1d7aa48a01094887250475f384d4bae08fd0616f9c405bb81d4174597ea",
                    input={
                        "debug": False,
                        "vad_onset": 0.5,
                        "audio_file": buffer,
                        "batch_size": 64,
                        "vad_offset": 0.363,
                        "diarization": True,
                        "huggingface_access_token": os.environ.get("HUGGINGFACE_TOKEN"),
                        "temperature": 0,
                        "align_output": True
                    }
                )
                
                if not output or "segments" not in output:
                    return []
                    
                return output["segments"]
                
            except Exception as e:
                logger.error(f"Replicate API call failed: {e}")
                return []
        logger.error(f"Replicate API call failed too many times")
        return []

    def _process_segments(self, segments: list[dict], context_info: list[dict], full_audio: np.ndarray) -> list[dict]:
        # Logic extracted and refined
        context_duration = context_info[-1]["end"] if context_info else 0.0
        
        # 1. Build map: ReplicateID -> PersistentID
        replicate_to_persistent = {}
        
        # We assume context segments come first.
        for seg in segments:
            if seg["end"] <= context_duration:
                mid = (seg["start"] + seg["end"]) / 2
                rep_spk = seg.get("speaker")
                if rep_spk:
                    for info in context_info:
                        if info["start"] <= mid < info["end"]:
                            # We found a mapping
                            # Note: handle conflict? Latest mapping wins?
                            replicate_to_persistent[rep_spk] = info["role"]
                            break
        
        # 2. Filter and map new segments
        final_results = []
        last_end = 0.0 # relative to new chunk start
        
        sorted_segments = [s for s in segments if s["start"] >= context_duration]
        
        for seg in sorted_segments:
            # Adjust timestamps relative to new chunk
            start = seg["start"] - context_duration
            end = seg["end"] - context_duration
            rep_spk = seg.get("speaker")
            
            persistent_role = "unknown"
            if rep_spk:
                if rep_spk in replicate_to_persistent:
                    persistent_role = replicate_to_persistent[rep_spk]
                else:
                    # New speaker found!
                    role_name = f"Speaker {self.next_speaker_id}"
                    self.next_speaker_id += 1
                    persistent_role = role_name
                    replicate_to_persistent[rep_spk] = role_name
                    
                    # Extract sample for registry
                    # sample start/end in full_audio = seg['start'], seg['end']
                    # We want ~2 seconds
                    
                    # Ensure we don't go out of bounds (though seg came from audio)
                    # Use integer indices
                    s_idx = int(seg["start"] * self.sample_rate)
                    e_idx = int(seg["end"] * self.sample_rate)
                    
                    # Limit to max duration
                    max_samples = int(self.sample_duration_sec * self.sample_rate)
                    if e_idx - s_idx > max_samples:
                        e_idx = s_idx + max_samples
                        
                    sample_audio = full_audio[s_idx:e_idx]
                    self.speaker_registry[role_name] = sample_audio
                    logger.info(f"Registered new speaker: {role_name}")
            
            # Gap detection (relative to new chunk)
            if start - last_end > self.gap_threshold:
                 final_results.append({
                    "role": "silence",
                    "content": "",
                    "start": last_end,
                    "end": start
                 })
            
            final_results.append({
                "role": persistent_role,
                "content": seg.get("text", "").strip(),
                "start": start,
                "end": end
            })
            last_end = end

        # Trailing silence (relative to new chunk)
        # full_audio length - context_duration = new_chunk duration
        new_chunk_duration = (len(full_audio) / self.sample_rate) - context_duration
        if new_chunk_duration - last_end > self.gap_threshold:
             final_results.append({
                "role": "silence",
                "content": "",
                "start": last_end,
                "end": new_chunk_duration
             })
             
        return final_results

class DiarizeHandler(AsyncStreamHandler):
    """Handler for the Gemini API"""

    def __init__(
        self,
        expected_layout: Literal["mono"] = "mono",
        output_sample_rate: int = 16000,
    ) -> None:
        super().__init__(
            expected_layout,
            output_sample_rate,
            input_sample_rate=16000,
        )
        self.input_queue: asyncio.Queue = asyncio.Queue()
        self.output_queue: asyncio.Queue = asyncio.Queue()
        self.quit: asyncio.Event = asyncio.Event()
        self.diarizer = Diarizer(sample_rate=16000, buffer_duration=10.0)

    def copy(self) -> "DiarizeHandler":
        return DiarizeHandler(
            expected_layout="mono",
            output_sample_rate=self.output_sample_rate,
        )

    async def start_up(self):
        logger.info("DiarizeHandler: start_up called")
        async for results in self.diarize_stream():
            if results:
                logger.debug(f"DiarizeHandler: got {len(results)} segments")
                # for result in results:
                try:
                    self.output_queue.put_nowait(AdditionalOutputs(results))
                except Exception as e:
                    logger.error(f"DiarizeHandler error queueing: {e}")

    async def diarize_stream(self) -> AsyncGenerator[list[dict], None]:
        logger.info("DiarizeHandler: diarize_stream generator started")
        while not self.quit.is_set():
            try:
                audio = await asyncio.wait_for(self.input_queue.get(), 0.1)
                array = decode_audio(audio)
                
                # yield results from diarizer
                results = await self.diarizer.process(array)
                if results:
                    yield results
                    
            except (asyncio.TimeoutError, TimeoutError):
                pass
            except Exception as e:
                logger.error(f"DiarizeHandler input queue error: {e}")

    async def receive(self, frame: tuple[int, np.ndarray]) -> None:
        _, array = frame
        array = array.squeeze()
        logger.debug(f"DiarizeHandler: received frame shape={array.shape}, dtype={array.dtype}, max={array.max() if array.size > 0 else 'N/A'}")
        audio_message = encode_audio(array)
        self.input_queue.put_nowait(audio_message)

    async def emit(self) -> tuple[int, np.ndarray] | None:
        return await wait_for_item(self.output_queue)

    def shutdown(self) -> None:
        self.quit.set()


def update_chatbot(chatbot: list[dict], response: dict | list[dict]):
    if isinstance(response, list):
        for item in response:
            # Map Speaker labels to user/assistant or keep if component handles it
            # For gr.Chatbot messages, we'll keep the speaker label as the name but role as user
            role = "user" if item.get("role") != "silence" else "assistant"
            chatbot.append({"role": role, "content": f"**{item.get('role')}**: {item.get('content')}" if item.get('content') else f"*{item.get('role')}*"})
    else:
        chatbot.append(response)
    return chatbot

chatbot = gr.Chatbot(type="messages", allow_tags=True)

stream = Stream(
    modality="audio",
    mode="send-receive",
    handler=DiarizeHandler(),
    additional_inputs=[chatbot],
    additional_outputs=[chatbot],
    additional_outputs_handler=update_chatbot,
    rtc_configuration=get_cloudflare_turn_credentials_async if get_space() else None,
    concurrency_limit=5 if get_space() else None,
    time_limit=90 if get_space() else None,
)


class InputData(BaseModel):
    webrtc_id: str


app = FastAPI()

stream.mount(app)


@app.post("/input_hook")
async def _(body: InputData):
    stream.set_input(body.webrtc_id)
    return {"status": "ok"}

@app.get("/outputs")
def _(webrtc_id: str):
    async def output_stream():
        import json

        async for output in stream.output_stream(webrtc_id):
            s = json.dumps(output.args[0])
            yield f"event: output\ndata: {s}\n\n"

    return StreamingResponse(output_stream(), media_type="text/event-stream")

@app.get("/")
async def index():
    rtc_config = await get_cloudflare_turn_credentials_async() if get_space() else None
    html_content = (current_dir / "index.html").read_text()
    html_content = html_content.replace("__RTC_CONFIGURATION__", json.dumps(rtc_config))
    return HTMLResponse(content=html_content)


if __name__ == "__main__":
    import os
    logging.basicConfig(level=logging.INFO)

    if (mode := os.getenv("MODE")) == "UI":
        stream.ui.launch(server_port=7860)
    elif mode == "PHONE":
        stream.fastphone(host="0.0.0.0", port=7860)
    else:
        import uvicorn

        uvicorn.run(app, host="0.0.0.0", port=7860)