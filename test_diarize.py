import asyncio
import logging
import pathlib
import aiohttp
import uuid
from aiortc import RTCPeerConnection, RTCSessionDescription
from aiortc.contrib.media import MediaPlayer, MediaRecorder

async def listen_to_outputs(webrtc_id: str):
    url = f"http://localhost:7860/outputs?webrtc_id={webrtc_id}"
    print(f"  Listening for outputs at {url}...")
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(url) as response:
                while True:
                    line = await response.content.readline()
                    if not line:
                        break
                    line = line.decode("utf-8").strip()
                    if line.startswith("data:"):
                        data_str = line[5:].strip()
                        try:
                            # It seems the server wraps it twice often in these hacks, but let's just print basic
                            print(f"  [Output Stream] {data_str}")
                        except Exception as e:
                            print(f"  [Output Stream] Error parsing: {e}")
    except asyncio.CancelledError:
        pass
    except Exception as e:
        print(f"  Error listening to outputs: {e}")

async def run_single_test(file_path: pathlib.Path, output_path: pathlib.Path, signaling_url: str):
    pc = RTCPeerConnection()
    player = MediaPlayer(str(file_path))
    recorder = MediaRecorder(str(output_path))

    @pc.on("track")
    def on_track(track):
        print(f"  Track received: {track.kind}")
        recorder.addTrack(track)

    # Add audio track from file
    if player.audio:
        pc.addTrack(player.audio)
    else:
        print(f"  No audio found in {file_path.name}")
        return

    # Create offer
    pc.createDataChannel("text")
    offer = await pc.createOffer()
    await pc.setLocalDescription(offer)

    # Send offer
    webrtc_id = str(uuid.uuid4())
    payload = {
        "sdp": pc.localDescription.sdp,
        "type": pc.localDescription.type,
        "webrtc_id": webrtc_id
    }

    # Start listening to outputs
    output_task = asyncio.create_task(listen_to_outputs(webrtc_id))

    # on ice candidate
    @pc.on("icecandidate")
    async def on_ice_candidate(candidate):
        if candidate:
            ice_payload = {
                "candidate": candidate,
                "webrtc_id": payload["webrtc_id"],
                "type": "ice-candidate"
            }
            print(f"  Sending ice candidate to {signaling_url}...")
            async with aiohttp.ClientSession() as session:
                async with session.post(signaling_url, json=ice_payload) as resp:
                    if resp.status != 200:
                        text = await resp.text()
                        print(f"  Error signaling: {resp.status} {text}")
                        await pc.close()
                        return


    print(f"  Sending offer to {signaling_url}...")
    async with aiohttp.ClientSession() as session:
        async with session.post(signaling_url, json=payload) as resp:
            if resp.status != 200:
                text = await resp.text()
                print(f"  Error signaling: {resp.status} {text}")
                output_task.cancel()
                await pc.close()
                return
            answer = await resp.json()

    await pc.setRemoteDescription(RTCSessionDescription(
        sdp=answer["sdp"],
        type=answer["type"]
    ))

    print("  Connection established. Recording...")
    await recorder.start()

    # instead of sleeping, wait for file to finish playing or for 45 seconds, whichver comes first
    timeout = 45
    sleep_time = 1
    while player and timeout > 0:
        await asyncio.sleep(sleep_time)
        timeout -= sleep_time

    print("  Stopping...")
    await recorder.stop()
    await pc.close()
    output_task.cancel()
    try:
        await output_task
    except asyncio.CancelledError:
        pass
    
    if output_path.exists():
        print(f"  Saved to {output_path} (Size: {output_path.stat().st_size} bytes)")
    else:
        print(f"  Error: Output file {output_path} was not created.")

async def test_diarize():
    data_dir = pathlib.Path("data")
    if not data_dir.exists():
        print("Data dir not found")
        return

    files = list(data_dir.glob("*.mp3"))
    signaling_url = "http://localhost:7860/webrtc/offer"
    
    # Filter files
    files_to_process = [f for f in files if "_returned" not in f.name and "temp" not in f.name]
    
    print(f"Found {len(files_to_process)} MP3 files to test.")

    for file_path in files_to_process:
        print(f"\nProcessing {file_path.name}...")
        output_name = file_path.stem + "_returned.wav"
        output_path = data_dir / output_name
        
        try:
            await run_single_test(file_path, output_path, signaling_url)
        except Exception as e:
            print(f"Error processing {file_path.name}: {e}")

if __name__ == "__main__":
    # Suppress excessive logging from aiortc/aiohttp
    logging.basicConfig(level=logging.WARNING) 
    asyncio.run(test_diarize())
