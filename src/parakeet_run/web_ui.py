"""Embedded self-contained local web UI."""

from __future__ import annotations

WEB_UI_HTML = """<!doctype html>
<html lang=\"en\">
<head>
  <meta charset=\"utf-8\">
  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">
  <title>parakeet-run live transcription</title>
  <style>
    :root { color-scheme: dark; }
    body { font-family: system-ui, sans-serif; margin: 0; background: #111827; color: #e5e7eb; }
    main { max-width: 1100px; margin: 0 auto; padding: 24px; display: grid; gap: 16px; }
    .card { background: #1f2937; border: 1px solid #374151; border-radius: 12px; padding: 16px; }
    h1, h2 { margin: 0 0 12px; }
    p { margin: 8px 0; }
    .row { display: flex; flex-wrap: wrap; gap: 12px; align-items: center; }
    button, input[type=file] { font: inherit; }
    button {
      padding: 10px 14px; border-radius: 8px; border: 1px solid #4b5563;
      background: #2563eb; color: white; cursor: pointer;
    }
    button.secondary { background: #374151; }
    button:disabled { opacity: 0.5; cursor: not-allowed; }
    .status { font-size: 0.95rem; color: #93c5fd; min-height: 1.4em; }
    .mono { font-family: ui-monospace, SFMono-Regular, monospace; }
    pre {
      white-space: pre-wrap; word-break: break-word; background: #0f172a;
      padding: 12px; border-radius: 8px; min-height: 120px;
    }
    .mutable-tail { color: #fbbf24; font-weight: 700; }
    ul { margin: 0; padding-left: 20px; max-height: 240px; overflow: auto; }
    li { margin: 4px 0; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 16px; }
  </style>
</head>
<body>
  <main>
    <section class=\"card\">
      <h1>parakeet-run live transcription demo</h1>
      <p id=\"summary\" class=\"mono\"></p>
      <p>This page stays self-contained: plain HTML, CSS, and JavaScript served by the existing FastAPI server.</p>
      <p id="compatNote" class="status"></p>
    </section>
    <section class=\"grid\">
      <div class=\"card\">
        <h2>Upload file</h2>
        <div class=\"row\">
          <input id=\"fileInput\" type=\"file\" accept=\"audio/wav\">
          <button id=\"uploadButton\">Transcribe uploaded file</button>
          <button id=\"streamFileButton\" class=\"secondary\">Stream file live</button>
        </div>
        <p class=\"status\" id=\"fileStatus\"></p>
      </div>
      <div class=\"card\">
        <h2>Live microphone</h2>
        <div class=\"row\">
          <button id=\"startMicButton\">Start mic streaming</button>
          <button id=\"stopMicButton\" class=\"secondary\" disabled>Stop mic</button>
        </div>
        <p class=\"status\" id=\"micStatus\"></p>
        <p class=\"mono\" id=\"micMeta\"></p>
      </div>
    </section>
    <section class=\"grid\">
      <div class=\"card\">
        <h2>Transcript</h2>
        <pre id=\"transcript\"></pre>
      </div>
      <div class=\"card\">
        <h2>Incoming chunks</h2>
        <ul id=\"chunkLog\"></ul>
      </div>
    </section>
  </main>
  <script>
    const summary = document.getElementById('summary');
    const transcriptEl = document.getElementById('transcript');
    const chunkLog = document.getElementById('chunkLog');
    const fileInput = document.getElementById('fileInput');
    const uploadButton = document.getElementById('uploadButton');
    const streamFileButton = document.getElementById('streamFileButton');
    const fileStatus = document.getElementById('fileStatus');
    const startMicButton = document.getElementById('startMicButton');
    const stopMicButton = document.getElementById('stopMicButton');
    const micStatus = document.getElementById('micStatus');
    const micMeta = document.getElementById('micMeta');

    summary.textContent = [
      `model_family={{ model_family }}`,
      `provider={{ provider }}`,
      `precision={{ precision }}`,
      `model_path={{ model_path }}`,
      `overlapping_window_streaming={{ streaming_enabled }}`,
      `mutable_tail_tokens={{ mutable_tail_tokens }}`,
      `mic_live_preset={{ mic_left_context_secs }}/{{ mic_chunk_secs }}/{{ mic_right_context_secs }}`,
      `backend_vad={{ backend_vad_enabled }}`,
      `backend_vad_threshold={{ backend_vad_threshold }}`,
      `vad_preroll_ms={{ mic_vad_preroll_ms }}`,
      `vad_hangover_ms={{ mic_vad_hangover_ms }}`,
    ].join(' ');

    let activeSocket = null;
    let activeMic = null;
    let fileStreamInProgress = false;
    let transcriptCommitted = [];
    let transcriptProvisional = '';
    const wsProtocol = location.protocol === 'https:' ? 'wss' : 'ws';
    const wsUrl = `${wsProtocol}://${location.host}/ws/live-transcriptions`;
    const micWsUrl = `${wsUrl}?mode=mic&vad=backend`;
    const browserMicWsUrl = `${wsUrl}?mode=mic`;
    const modelFamily = '{{ model_family }}';
    const overlappingWindowStreamingEnabled = {{ streaming_enabled }};
    const backendMicVadEnabled = {{ backend_vad_enabled }};
    const liveWebSocketSupported = overlappingWindowStreamingEnabled || modelFamily === 'nemotron-streaming';
    const compatNote = document.getElementById('compatNote');
    compatNote.textContent = modelFamily === 'nemotron-streaming'
      ? 'Nemotron mode: upload, file streaming, and live mic use the cache-aware Nemotron live session; '
        + 'overlapping-window mode is not required.'
      : 'Parakeet mode: live file/mic streaming requires overlapping-window streaming to be enabled on the server.';
    if (!liveWebSocketSupported) {
      streamFileButton.disabled = true;
      startMicButton.disabled = true;
      fileStatus.textContent = 'Live file streaming is disabled; upload transcription still works.';
      micStatus.textContent = 'Live mic is disabled; restart with --enable-overlapping-window-streaming.';
    }
    const micVadConfig = {
      prerollMs: {{ mic_vad_preroll_ms }},
      silenceHangoverMs: {{ mic_vad_hangover_ms }},
      rmsThreshold: {{ mic_vad_rms_threshold }},
      backendThreshold: {{ backend_vad_threshold }},
      sampleRate: 16000,
    };

    function escapeHtml(text) {
      return (text || '')
        .replaceAll('&', '&amp;')
        .replaceAll('<', '&lt;')
        .replaceAll('>', '&gt;');
    }

    function renderTranscriptText(text, { highlightTail }) {
      const value = text || '';
      const tokens = value.split(/(\\s+)/);
      const wordIndexes = [];
      for (let index = 0; index < tokens.length; index += 1) {
        if (tokens[index].trim()) {
          wordIndexes.push(index);
        }
      }
      const mutableCount = highlightTail ? Math.min({{ mutable_tail_tokens }}, wordIndexes.length) : 0;
      const mutableStartWordIndex = wordIndexes.length - mutableCount;
      let seenWords = 0;
      return tokens.map((token) => {
        if (!token.trim()) {
          return escapeHtml(token);
        }
        const escaped = escapeHtml(token);
        const shouldHighlight = highlightTail && seenWords >= mutableStartWordIndex;
        seenWords += 1;
        return shouldHighlight ? `<span class="mutable-tail">${escaped}</span>` : escaped;
      }).join('');
    }

    function renderTranscriptState() {
      const parts = transcriptCommitted.map((text) => renderTranscriptText(text, { highlightTail: false }));
      if (transcriptProvisional) {
        parts.push(renderTranscriptText(transcriptProvisional, { highlightTail: true }));
      }
      transcriptEl.innerHTML = parts.join('\\n');
    }

    function resetTranscriptState() {
      transcriptCommitted = [];
      transcriptProvisional = '';
      renderTranscriptState();
    }

    function showStandaloneTranscript(text, { highlightTail = false } = {}) {
      transcriptCommitted = [];
      transcriptProvisional = text || '';
      if (!highlightTail && transcriptProvisional) {
        transcriptCommitted = [transcriptProvisional];
        transcriptProvisional = '';
      }
      renderTranscriptState();
    }

    function showLiveProvisionalTranscript(text) {
      transcriptProvisional = text || '';
      renderTranscriptState();
    }

    function commitLiveTranscript(text) {
      const normalized = (text || '').trim();
      if (normalized) {
        transcriptCommitted.push(normalized);
      }
      transcriptProvisional = '';
      renderTranscriptState();
    }

    function appendChunkLog(message) {
      const item = document.createElement('li');
      item.textContent = `${new Date().toLocaleTimeString()} — ${message}`;
      chunkLog.prepend(item);
      while (chunkLog.children.length > 100) {
        chunkLog.removeChild(chunkLog.lastChild);
      }
    }

    function resetStreamUi(statusTarget) {
      resetTranscriptState();
      chunkLog.innerHTML = '';
      statusTarget.textContent = '';
    }

    function handleSocketEvent(payload, statusTarget, { liveMicUtterance = false } = {}) {
      if (typeof payload.text === 'string') {
        if (liveMicUtterance && payload.event === 'transcript.delta') {
          showLiveProvisionalTranscript(payload.text);
        } else if (liveMicUtterance && payload.event === 'transcript.completed') {
          commitLiveTranscript(payload.text);
        } else {
          showStandaloneTranscript(payload.text, { highlightTail: payload.event === 'transcript.delta' });
        }
      }
      if (payload.event === 'transcript.delta') {
        statusTarget.textContent = payload.note || 'Receiving provisional transcript updates…';
        return false;
      }
      if (payload.event === 'transcript.completed') {
        statusTarget.textContent = liveMicUtterance ? 'Utterance completed; waiting for speech…' : 'Completed';
        return true;
      }
      if (payload.event === 'transcript.error') {
        throw new Error(payload.detail || 'Streaming request failed');
      }
      return false;
    }

    async function streamViaWebSocket(sendChunks, statusTarget) {
      resetStreamUi(statusTarget);
      if (activeSocket && activeSocket.readyState <= WebSocket.OPEN) {
        activeSocket.close(1000);
      }
      const socket = new WebSocket(wsUrl);
      socket.binaryType = 'arraybuffer';
      activeSocket = socket;
      let opened = false;
      try {
        await new Promise((resolve, reject) => {
          socket.onopen = () => {
            opened = true;
            resolve();
          };
          socket.onerror = () => reject(new Error('WebSocket connection failed'));
          socket.onclose = (event) => {
            if (!opened) {
              reject(new Error(`WebSocket closed before opening (${event.code})`));
            }
          };
        });
        const completion = new Promise((resolve, reject) => {
          socket.onmessage = (event) => {
            try {
              const done = handleSocketEvent(JSON.parse(event.data), statusTarget);
              if (done) {
                resolve();
              }
            } catch (error) {
              reject(error);
            }
          };
          socket.onerror = () => reject(new Error('WebSocket stream failed'));
          socket.onclose = (event) => {
            if (event.code !== 1000 && event.code !== 1005) {
              reject(new Error(`WebSocket closed unexpectedly (${event.code})`));
            }
          };
        });
        await sendChunks(socket);
        socket.send('end');
        await completion;
      } finally {
        if (socket.readyState <= WebSocket.OPEN) {
          socket.close(1000);
        }
        if (activeSocket === socket) {
          activeSocket = null;
        }
      }
    }

    function makeWavHeader({ sampleRate, channelCount, bitsPerSample }) {
      const blockAlign = channelCount * bitsPerSample / 8;
      const byteRate = sampleRate * blockAlign;
      const buffer = new ArrayBuffer(44);
      const view = new DataView(buffer);
      const writeAscii = (offset, text) => {
        for (let index = 0; index < text.length; index += 1) {
          view.setUint8(offset + index, text.charCodeAt(index));
        }
      };
      writeAscii(0, 'RIFF');
      view.setUint32(4, 0xffffffff, true);
      writeAscii(8, 'WAVE');
      writeAscii(12, 'fmt ');
      view.setUint32(16, 16, true);
      view.setUint16(20, 1, true);
      view.setUint16(22, channelCount, true);
      view.setUint32(24, sampleRate, true);
      view.setUint32(28, byteRate, true);
      view.setUint16(32, blockAlign, true);
      view.setUint16(34, bitsPerSample, true);
      writeAscii(36, 'data');
      view.setUint32(40, 0xffffffff, true);
      return new Uint8Array(buffer);
    }

    function downsampleTo16k(float32Array, inputRate) {
      if (inputRate === 16000) {
        return float32Array;
      }
      const ratio = inputRate / 16000;
      const outputLength = Math.max(1, Math.round(float32Array.length / ratio));
      const result = new Float32Array(outputLength);
      let sourceIndex = 0;
      for (let outputIndex = 0; outputIndex < outputLength; outputIndex += 1) {
        const nextSourceIndex = Math.min(float32Array.length, Math.round((outputIndex + 1) * ratio));
        let sum = 0;
        let count = 0;
        for (; sourceIndex < nextSourceIndex; sourceIndex += 1) {
          sum += float32Array[sourceIndex];
          count += 1;
        }
        result[outputIndex] = count > 0 ? sum / count : 0;
      }
      return result;
    }

    function floatToInt16Bytes(float32Array) {
      const output = new Int16Array(float32Array.length);
      for (let index = 0; index < float32Array.length; index += 1) {
        const sample = Math.max(-1, Math.min(1, float32Array[index]));
        output[index] = sample < 0 ? sample * 0x8000 : sample * 0x7fff;
      }
      return new Uint8Array(output.buffer);
    }

    async function decodeFileTo16kMonoPcmBytes(file) {
      const AudioContextClass = window.AudioContext || window.webkitAudioContext;
      if (!AudioContextClass) {
        throw new Error('Web Audio decoding is unavailable in this browser');
      }
      const audioContext = new AudioContextClass();
      try {
        const arrayBuffer = await file.arrayBuffer();
        const audioBuffer = await audioContext.decodeAudioData(arrayBuffer);
        const mixed = new Float32Array(audioBuffer.length);
        for (let channel = 0; channel < audioBuffer.numberOfChannels; channel += 1) {
          const data = audioBuffer.getChannelData(channel);
          for (let index = 0; index < data.length; index += 1) {
            mixed[index] += data[index] / audioBuffer.numberOfChannels;
          }
        }
        return floatToInt16Bytes(downsampleTo16k(mixed, audioBuffer.sampleRate));
      } finally {
        if (typeof audioContext.close === 'function') {
          await audioContext.close();
        }
      }
    }

    function computeRms(float32Array) {
      if (float32Array.length === 0) {
        return 0;
      }
      let sumSquares = 0;
      for (let index = 0; index < float32Array.length; index += 1) {
        sumSquares += float32Array[index] * float32Array[index];
      }
      return Math.sqrt(sumSquares / float32Array.length);
    }

    function openMicUtteranceSocket(statusTarget, utteranceIndex) {
      const socket = new WebSocket(browserMicWsUrl);
      const pendingChunks = [];
      let socketOpened = false;
      let socketSettled = false;
      let socketError = null;
      let completionResolve;
      let openResolve;
      activeSocket = socket;
      const openPromise = new Promise((resolve) => {
        openResolve = resolve;
      });
      const completion = new Promise((resolve) => {
        completionResolve = resolve;
      });
      const fail = (message) => {
        if (!socketSettled) {
          socketSettled = true;
          socketError = new Error(message);
          openResolve();
          completionResolve('');
        }
      };
      socket.onopen = () => {
        socketOpened = true;
        openResolve();
        socket.send(makeWavHeader({
          sampleRate: micVadConfig.sampleRate,
          channelCount: 1,
          bitsPerSample: 16,
        }));
        while (pendingChunks.length > 0) {
          socket.send(pendingChunks.shift());
        }
        appendChunkLog(`mic utterance ${utteranceIndex} opened`);
      };
      socket.onmessage = (event) => {
        try {
          const payload = JSON.parse(event.data);
          const done = handleSocketEvent(payload, statusTarget, { liveMicUtterance: true });
          if (done && !socketSettled) {
            socketSettled = true;
            completionResolve(payload.text || '');
          }
        } catch (error) {
          fail(error.message || 'WebSocket stream failed');
        }
      };
      socket.onerror = () => {
        fail(`mic utterance ${utteranceIndex} WebSocket stream failed`);
      };
      socket.onclose = (event) => {
        if (activeSocket === socket) {
          activeSocket = null;
        }
        if (!socketSettled && event.code !== 1000 && event.code !== 1005) {
          fail(`mic utterance ${utteranceIndex} closed unexpectedly (${event.code})`);
        }
      };
      return {
        utteranceIndex,
        send(bytes) {
          if (socketOpened && socket.readyState === WebSocket.OPEN) {
            socket.send(bytes);
            return;
          }
          pendingChunks.push(bytes);
        },
        async end() {
          await openPromise;
          if (socketError) {
            throw socketError;
          }
          if (socket.readyState === WebSocket.OPEN) {
            socket.send('end');
          }
          const finalText = await completion;
          if (socketError) {
            throw socketError;
          }
          if (socket.readyState <= WebSocket.OPEN) {
            socket.close(1000);
          }
          return finalText;
        },
        close(code = 1000) {
          if (socket.readyState <= WebSocket.OPEN) {
            socket.close(code);
          }
        },
      };
    }

    function openContinuousMicSocket(statusTarget) {
      const socket = new WebSocket(micWsUrl);
      const pendingChunks = [];
      let socketOpened = false;
      let socketClosed = false;
      let socketError = null;
      let openResolve;
      let openReject;
      let closeResolve;
      activeSocket = socket;
      const openPromise = new Promise((resolve, reject) => {
        openResolve = resolve;
        openReject = reject;
      });
      const closedPromise = new Promise((resolve) => {
        closeResolve = resolve;
      });
      const fail = (message) => {
        if (!socketError) {
          socketError = new Error(message);
          openReject(socketError);
        }
      };
      socket.binaryType = 'arraybuffer';
      socket.onopen = () => {
        socketOpened = true;
        socket.send(makeWavHeader({
          sampleRate: micVadConfig.sampleRate,
          channelCount: 1,
          bitsPerSample: 16,
        }));
        while (pendingChunks.length > 0) {
          socket.send(pendingChunks.shift());
        }
        appendChunkLog('mic backend VAD socket opened');
        openResolve();
      };
      socket.onmessage = (event) => {
        try {
          const payload = JSON.parse(event.data);
          handleSocketEvent(payload, statusTarget, { liveMicUtterance: true });
        } catch (error) {
          socketError = error;
          statusTarget.textContent = `Error: ${error.message}`;
        }
      };
      socket.onerror = () => {
        fail('backend VAD microphone stream failed');
      };
      socket.onclose = (event) => {
        socketClosed = true;
        if (activeSocket === socket) {
          activeSocket = null;
        }
        if (!socketError && event.code !== 1000 && event.code !== 1005) {
          socketError = new Error(`backend VAD microphone socket closed unexpectedly (${event.code})`);
        }
        closeResolve();
      };
      return {
        async ready() {
          await openPromise;
        },
        send(bytes) {
          if (socketOpened && socket.readyState === WebSocket.OPEN) {
            socket.send(bytes);
            return;
          }
          pendingChunks.push(bytes);
        },
        async end() {
          await openPromise;
          if (socket.readyState === WebSocket.OPEN) {
            socket.send('end');
          }
          await closedPromise;
          if (socketError) {
            throw socketError;
          }
        },
        close(code = 1000) {
          if (socketClosed) {
            return;
          }
          if (socket.readyState <= WebSocket.OPEN) {
            socket.close(code);
          }
        },
      };
    }

    uploadButton.addEventListener('click', async () => {
      const file = fileInput.files[0];
      if (!file) {
        fileStatus.textContent = 'Choose a WAV file first.';
        return;
      }
      const formData = new FormData();
      formData.append('file', file);
      fileStatus.textContent = modelFamily === 'nemotron-streaming'
        ? 'Uploading and transcribing with Nemotron… first request may take a while.'
        : 'Uploading and transcribing…';
      uploadButton.disabled = true;
      streamFileButton.disabled = true;
      resetTranscriptState();
      try {
        const response = await fetch('/v1/audio/transcriptions', { method: 'POST', body: formData });
        const payload = await response.json();
        if (!response.ok) {
          throw new Error(payload.detail || JSON.stringify(payload));
        }
        showStandaloneTranscript(payload.text || '');
        fileStatus.textContent = 'Completed';
      } catch (error) {
        fileStatus.textContent = `Error: ${error.message}`;
      } finally {
        uploadButton.disabled = false;
        streamFileButton.disabled = !liveWebSocketSupported;
      }
    });

    streamFileButton.addEventListener('click', async () => {
      const file = fileInput.files[0];
      if (!file) {
        fileStatus.textContent = 'Choose a WAV file first.';
        return;
      }
      if (!liveWebSocketSupported) {
        fileStatus.textContent = 'Live file streaming is disabled on this server.';
        return;
      }
      if (fileStreamInProgress) {
        fileStatus.textContent = 'A file stream is already in progress.';
        return;
      }
      fileStreamInProgress = true;
      uploadButton.disabled = true;
      streamFileButton.disabled = true;
      try {
        if (modelFamily === 'nemotron-streaming') {
          fileStatus.textContent = 'Decoding and normalizing file to 16 kHz mono for Nemotron live streaming…';
          const pcmBytes = await decodeFileTo16kMonoPcmBytes(file);
          await streamViaWebSocket(async (socket) => {
            const chunkSize = 64 * 1024;
            socket.send(makeWavHeader({
              sampleRate: micVadConfig.sampleRate,
              channelCount: 1,
              bitsPerSample: 16,
            }));
            appendChunkLog('file normalized WAV header — 16 kHz mono PCM');
            for (let offset = 0; offset < pcmBytes.byteLength; offset += chunkSize) {
              const chunk = pcmBytes.slice(offset, offset + chunkSize);
              socket.send(chunk);
              appendChunkLog(`file normalized chunk ${(offset / chunkSize) + 1} — ${chunk.byteLength} bytes`);
              await new Promise((resolve) => setTimeout(resolve, 120));
            }
          }, fileStatus);
          return;
        }
        await streamViaWebSocket(async (socket) => {
          const chunkSize = 64 * 1024;
          for (let offset = 0; offset < file.size; offset += chunkSize) {
            const chunk = new Uint8Array(await file.slice(offset, offset + chunkSize).arrayBuffer());
            socket.send(chunk);
            appendChunkLog(`file chunk ${(offset / chunkSize) + 1} — ${chunk.byteLength} bytes`);
            await new Promise((resolve) => setTimeout(resolve, 120));
          }
        }, fileStatus);
      } catch (error) {
        fileStatus.textContent = `Error: ${error.message}`;
      } finally {
        fileStreamInProgress = false;
        uploadButton.disabled = false;
        streamFileButton.disabled = !liveWebSocketSupported;
      }
    });

    async function stopActiveMic({ finalizeCurrentUtterance, statusMessage }) {
      if (!activeMic) {
        return;
      }
      const mic = activeMic;
      activeMic = null;
      await mic.stop({ finalizeCurrentUtterance });
      startMicButton.disabled = false;
      stopMicButton.disabled = true;
      micStatus.textContent = statusMessage;
    }

    async function startMicWithBrowserVad(stream, audioContext, source, processor) {
      let stopped = false;
      let preRollChunks = [];
      let preRollDurationMs = 0;
      let currentUtterance = null;
      let silenceDurationMs = 0;
      let utteranceCount = 0;

      const queuePreRollChunk = (chunk) => {
        preRollChunks.push(chunk);
        preRollDurationMs += chunk.durationMs;
        while (preRollDurationMs > micVadConfig.prerollMs && preRollChunks.length > 1) {
          preRollDurationMs -= preRollChunks.shift().durationMs;
        }
      };

      const finalizeUtterance = async (utterance, reason) => {
        appendChunkLog(`mic utterance ${utterance.utteranceIndex} finalizing (${reason})`);
        micStatus.textContent = 'Finalizing utterance…';
        await utterance.end();
      };

      const stopCapture = async ({ finalizeCurrentUtterance }) => {
        if (stopped) {
          return;
        }
        stopped = true;
        processor.onaudioprocess = null;
        processor.disconnect();
        source.disconnect();
        stream.getTracks().forEach((track) => track.stop());
        if (finalizeCurrentUtterance && currentUtterance) {
          const utterance = currentUtterance;
          currentUtterance = null;
          try {
            await finalizeUtterance(utterance, 'manual stop');
          } catch (error) {
            micStatus.textContent = `Error: ${error.message}`;
          }
        } else if (currentUtterance) {
          currentUtterance.close(1000);
          currentUtterance = null;
        }
        if (activeSocket && activeSocket.readyState <= WebSocket.OPEN) {
          activeSocket.close(1000);
        }
        await audioContext.close();
      };

      processor.onaudioprocess = (event) => {
        if (stopped) {
          return;
        }
        const input = event.inputBuffer.getChannelData(0);
        const downsampled = downsampleTo16k(new Float32Array(input), audioContext.sampleRate);
        const durationMs = Math.max(1, Math.round(downsampled.length * 1000 / micVadConfig.sampleRate));
        const rms = computeRms(downsampled);
        const bytes = floatToInt16Bytes(downsampled);
        const chunk = { bytes, durationMs };
        const isSpeech = rms >= micVadConfig.rmsThreshold;
        queuePreRollChunk(chunk);

        if (!currentUtterance) {
          if (!isSpeech) {
            return;
          }
          utteranceCount += 1;
          currentUtterance = openMicUtteranceSocket(micStatus, utteranceCount);
          micStatus.textContent = 'Speech detected — streaming utterance…';
          appendChunkLog(
            `speech detected — utterance ${utteranceCount} starting (rms=${rms.toFixed(3)})`
          );
          for (const preRollChunk of preRollChunks) {
            currentUtterance.send(preRollChunk.bytes);
          }
          preRollChunks = [];
          preRollDurationMs = 0;
          silenceDurationMs = 0;
          return;
        }

        currentUtterance.send(bytes);
        appendChunkLog(
          `mic utterance ${currentUtterance.utteranceIndex} chunk — ${bytes.byteLength} bytes rms=${rms.toFixed(3)}`
        );
        silenceDurationMs = isSpeech ? 0 : silenceDurationMs + durationMs;
        if (silenceDurationMs < micVadConfig.silenceHangoverMs) {
          return;
        }
        const utterance = currentUtterance;
        currentUtterance = null;
        silenceDurationMs = 0;
        void finalizeUtterance(utterance, `silence ${micVadConfig.silenceHangoverMs}ms`).catch((error) => {
          micStatus.textContent = `Error: ${error.message}`;
        });
      };

      source.connect(processor);
      processor.connect(audioContext.destination);
      micStatus.textContent = 'Waiting for speech…';
      micMeta.textContent = [
        `browser_rate=${audioContext.sampleRate}Hz`,
        '→ server_rate=16000Hz mono PCM WAV via WebSocket',
        'vad_mode=browser_rms_fallback',
        `vad_rms_threshold=${micVadConfig.rmsThreshold}`,
        `vad_preroll_ms=${micVadConfig.prerollMs}`,
        `vad_hangover_ms=${micVadConfig.silenceHangoverMs}`,
        `mic_live_preset={{ mic_left_context_secs }}/{{ mic_chunk_secs }}/{{ mic_right_context_secs }}`,
      ].join(' ');

      return {
        async stop({ finalizeCurrentUtterance }) {
          await stopCapture({ finalizeCurrentUtterance });
        },
      };
    }

    async function startMicWithBackendVad(stream, audioContext, source, processor) {
      let stopped = false;
      const socket = openContinuousMicSocket(micStatus);

      const stopCapture = async ({ finalizeCurrentUtterance }) => {
        if (stopped) {
          return;
        }
        stopped = true;
        processor.onaudioprocess = null;
        processor.disconnect();
        source.disconnect();
        stream.getTracks().forEach((track) => track.stop());
        if (finalizeCurrentUtterance) {
          await socket.end();
        } else {
          socket.close(1000);
        }
        await audioContext.close();
      };

      processor.onaudioprocess = (event) => {
        if (stopped) {
          return;
        }
        const input = event.inputBuffer.getChannelData(0);
        const downsampled = downsampleTo16k(new Float32Array(input), audioContext.sampleRate);
        const bytes = floatToInt16Bytes(downsampled);
        socket.send(bytes);
        appendChunkLog(`mic backend chunk — ${bytes.byteLength} bytes PCM`);
      };

      source.connect(processor);
      processor.connect(audioContext.destination);
      await socket.ready();
      micStatus.textContent = 'Listening… backend VAD will segment speech';
      micMeta.textContent = [
        `browser_rate=${audioContext.sampleRate}Hz`,
        '→ server_rate=16000Hz mono PCM WAV via WebSocket',
        'vad_mode=backend_silero',
        `vad_threshold=${micVadConfig.backendThreshold}`,
        `vad_preroll_ms=${micVadConfig.prerollMs}`,
        `vad_hangover_ms=${micVadConfig.silenceHangoverMs}`,
        `mic_live_preset={{ mic_left_context_secs }}/{{ mic_chunk_secs }}/{{ mic_right_context_secs }}`,
      ].join(' ');

      return {
        async stop({ finalizeCurrentUtterance }) {
          await stopCapture({ finalizeCurrentUtterance });
        },
      };
    }

    startMicButton.addEventListener('click', async () => {
      if (activeMic) {
        return;
      }
      resetStreamUi(micStatus);
      if (!liveWebSocketSupported) {
        micStatus.textContent = 'Live mic is disabled on this server.';
        return;
      }
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        const audioContext = new (window.AudioContext || window.webkitAudioContext)();
        const source = audioContext.createMediaStreamSource(stream);
        const processor = audioContext.createScriptProcessor(4096, 1, 1);
        startMicButton.disabled = true;
        stopMicButton.disabled = false;
        if (backendMicVadEnabled) {
          try {
            activeMic = await startMicWithBackendVad(stream, audioContext, source, processor);
            return;
          } catch (error) {
            appendChunkLog(`backend VAD unavailable, falling back to browser RMS (${error.message})`);
          }
        }
        activeMic = await startMicWithBrowserVad(stream, audioContext, source, processor);
      } catch (error) {
        micStatus.textContent = `Error: ${error.message}`;
        startMicButton.disabled = false;
        stopMicButton.disabled = true;
      }
    });

    stopMicButton.addEventListener('click', async () => {
      await stopActiveMic({ finalizeCurrentUtterance: true, statusMessage: 'Stopped' });
    });
  </script>
</body>
</html>
"""


def render_web_ui(
    *,
    provider: str,
    precision: str,
    model_family: str,
    model_path: str,
    streaming_enabled: str,
    mutable_tail_tokens: str,
    backend_vad_enabled: str,
    backend_vad_threshold: str,
    mic_left_context_secs: str,
    mic_chunk_secs: str,
    mic_right_context_secs: str,
    mic_vad_preroll_ms: str,
    mic_vad_hangover_ms: str,
    mic_vad_rms_threshold: str,
) -> str:
    return (
        WEB_UI_HTML.replace("{{ provider }}", provider)
        .replace("{{ precision }}", precision)
        .replace("{{ model_family }}", model_family)
        .replace("{{ model_path }}", model_path)
        .replace("{{ streaming_enabled }}", streaming_enabled)
        .replace("{{ mutable_tail_tokens }}", mutable_tail_tokens)
        .replace("{{ backend_vad_enabled }}", backend_vad_enabled)
        .replace("{{ backend_vad_threshold }}", backend_vad_threshold)
        .replace("{{ mic_left_context_secs }}", mic_left_context_secs)
        .replace("{{ mic_chunk_secs }}", mic_chunk_secs)
        .replace("{{ mic_right_context_secs }}", mic_right_context_secs)
        .replace("{{ mic_vad_preroll_ms }}", mic_vad_preroll_ms)
        .replace("{{ mic_vad_hangover_ms }}", mic_vad_hangover_ms)
        .replace("{{ mic_vad_rms_threshold }}", mic_vad_rms_threshold)
    )
