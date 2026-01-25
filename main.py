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
    def __init__(self, sample_rate=16000, buffer_duration=4.0):
        self.sample_rate = sample_rate
        self.buffer_size = int(sample_rate * buffer_duration)
        self.buffer = np.array([], dtype=np.int16)
        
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
                # Run Replicate in a separate thread to avoid blocking the event loop
                results = await asyncio.to_thread(self._run_replicate, chunk)
            except Exception as e:
                logger.error(f"Replicate error: {e}")
                
        return results

    def _run_replicate(self, audio_data: np.ndarray) -> list[dict]:
        logger.info(f"Sending {len(audio_data)} samples to Replicate")
        
        # Write to memory buffer
        buffer = io.BytesIO()
        sf.write(buffer, audio_data, self.sample_rate, format="WAV")
        buffer.seek(0)
        
        try:
            output = replicate.run(
                "victor-upmeet/whisperx:84d2ad2d6194fe98a17d2b60bef1c7f910c46b2f6fd38996ca457afd9c8abfcb",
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
            
            # format output
            # output is a dict with 'segments' list
            if not output or "segments" not in output:
                return []
                
            formatted_results = []
            segments = output["segments"]
            
            # TODO: gap detection for silence could be done here if needed
            # For now, just return speaker segments.
            
            for seg in segments:
                formatted_results.append({
                    "role": seg.get("speaker", "unknown"),
                    "content": seg.get("text", "").strip(),
                    "start": seg.get("start"),
                    "end": seg.get("end")
                })
                
            return formatted_results
            
        except Exception as e:
            logger.error(f"Replicate API call failed: {e}")
            raise e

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


def update_chatbot(chatbot: list[dict], response: dict):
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