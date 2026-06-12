// api/generate.js
//
// Serverless function (Vercel) that proxies a lecture transcript to Gemini
// using a server-side API key (set as an environment variable GEMINI_API_KEY
// in your Vercel project settings — never exposed to the browser).
//
// The frontend POSTs { transcript: "..." } to /api/generate and gets back
// the structured study pack JSON: { notes, quiz, flashcards, key_terms }

const SYSTEM_PROMPT = `You are a study assistant that converts raw lecture transcripts into structured study material.
Respond with ONLY a valid JSON object, no markdown fences, no preamble, matching exactly this schema:

{
  "notes": [
    { "heading": "string", "points": ["string", "string"] }
  ],
  "quiz": [
    { "question": "string", "options": ["string","string","string","string"], "correctIndex": 0 }
  ],
  "flashcards": [
    { "front": "string", "back": "string" }
  ],
  "key_terms": [
    { "term": "string", "definition": "string" }
  ]
}

Generate 3-6 note sections with 2-5 bullet points each, 5 quiz questions with 4 options each,
5-8 flashcards, and 3-6 key terms. Base everything strictly on the transcript content.
If the transcript is messy or has filler words, clean it up and extract the substantive ideas.`;

const MODELS = ['gemini-2.5-flash-lite', 'gemini-2.5-flash', 'gemini-3-flash'];

// Very small in-memory rate limiter (per serverless instance — not perfect,
// but stops a single client from hammering the endpoint in a burst).
// For real multi-user protection, use Vercel KV or Upstash Redis instead.
const requestLog = new Map();
const RATE_LIMIT_WINDOW_MS = 60 * 1000;
const RATE_LIMIT_MAX = 5;

function isRateLimited(ip) {
  const now = Date.now();
  const timestamps = (requestLog.get(ip) || []).filter(t => now - t < RATE_LIMIT_WINDOW_MS);
  timestamps.push(now);
  requestLog.set(ip, timestamps);
  return timestamps.length > RATE_LIMIT_MAX;
}

export default async function handler(req, res) {
  // CORS — allow requests from anywhere (adjust to your domain if you want to lock it down)
  res.setHeader('Access-Control-Allow-Origin', '*');
  res.setHeader('Access-Control-Allow-Methods', 'POST, OPTIONS');
  res.setHeader('Access-Control-Allow-Headers', 'Content-Type');

  if (req.method === 'OPTIONS') {
    return res.status(200).end();
  }

  if (req.method !== 'POST') {
    return res.status(405).json({ error: 'Method not allowed' });
  }

  const ip = req.headers['x-forwarded-for'] || req.socket?.remoteAddress || 'unknown';
  if (isRateLimited(ip)) {
    return res.status(429).json({ error: 'Too many requests. Wait a minute and try again.' });
  }

  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    return res.status(500).json({ error: 'Server is missing GEMINI_API_KEY configuration.' });
  }

  const { transcript } = req.body || {};
  if (!transcript || typeof transcript !== 'string' || transcript.trim().length < 20) {
    return res.status(400).json({ error: 'Transcript is too short.' });
  }

  // Cap transcript length to keep token usage predictable
  const trimmedTranscript = transcript.slice(0, 20000);

  const promptText = `${SYSTEM_PROMPT}\n\nLecture transcript:\n\n${trimmedTranscript}`;

  let lastError = null;

  for (const model of MODELS) {
    try {
      const result = await callGemini(model, promptText, apiKey);
      return res.status(200).json(result);
    } catch (err) {
      lastError = err;
      // Only fall through to the next model on a 404 (model unavailable)
      if (err.status !== 404) break;
    }
  }

  const status = lastError?.status && lastError.status !== 404 ? lastError.status : 502;
  return res.status(status).json({ error: lastError?.message || 'Generation failed.' });
}

async function callGemini(model, promptText, apiKey) {
  const url = `https://generativelanguage.googleapis.com/v1beta/models/${model}:generateContent?key=${encodeURIComponent(apiKey)}`;

  const response = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      contents: [{ role: 'user', parts: [{ text: promptText }] }],
      generationConfig: {
        temperature: 0.4,
        responseMimeType: 'application/json'
      }
    })
  });

  if (!response.ok) {
    const errBody = await response.text();
    let detail = '';
    try { detail = JSON.parse(errBody).error?.message || ''; } catch (e) {}
    const error = new Error(
      response.status === 429
        ? 'Rate limit hit on the server\'s API key. Try again in a minute.'
        : `Gemini API error ${response.status}${detail ? ': ' + detail : ''}`
    );
    error.status = response.status;
    throw error;
  }

  const data = await response.json();
  const text = data?.candidates?.[0]?.content?.parts?.[0]?.text;
  if (!text) {
    const error = new Error('No response from model');
    error.status = 502;
    throw error;
  }

  let clean = text.trim();
  clean = clean.replace(/^```json\s*/i, '').replace(/^```\s*/i, '').replace(/```\s*$/i, '');

  try {
    return JSON.parse(clean);
  } catch (e) {
    const error = new Error('Could not parse study pack from model response');
    error.status = 502;
    throw error;
  }
}
