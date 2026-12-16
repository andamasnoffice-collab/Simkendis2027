import express from 'express';
import crypto from 'crypto';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import dotenv from 'dotenv';
import { GoogleGenAI } from '@google/genai';
import { createServer as createViteServer } from 'vite';

dotenv.config();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT || 3000);
const MODEL_NAME = 'gemini-4-hydrogen';
const BACKUP_MODEL_NAME = 'gemini-3.5-flash-lite';
const VALID_GEMINI_MODELS = new Set([MODEL_NAME, BACKUP_MODEL_NAME]);
const VALID_THINKING_LEVELS = new Set(['low', 'medium', 'high']);
const ADMIN_DATA_DIR = path.resolve(__dirname, 'data');
const ADMIN_AUTH_FILE = path.resolve(ADMIN_DATA_DIR, 'admin-auth.json');
const ADMIN_TOKEN_TTL_MS = 12 * 60 * 60 * 1000;
const SESSION_SIGNING_KEY =
  process.env.ADMIN_SESSION_SECRET && process.env.ADMIN_SESSION_SECRET.length >= 16
    ? crypto.createHash('sha256').update(process.env.ADMIN_SESSION_SECRET).digest()
    : crypto.randomBytes(32);

const ALLOWED_MIME_TYPES = new Set([
  'image/jpeg',
  'image/jpg',
  'image/png',
  'image/webp',
  'image/gif',
  'application/pdf',
]);

function getGeminiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    throw new Error(
      'GEMINI_API_KEY belum dikonfigurasi pada server. Pastikan API key tersedia di Settings > Secrets.'
    );
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

function normalizePlate(raw: unknown): { formatted: string; compact: string } {
  const cleaned = String(raw ?? '')
    .toUpperCase()
    .split('/')[0]
    .replace(/[^A-Z0-9\s]/g, ' ')
    .trim();

  if (!cleaned) return { formatted: '', compact: '' };

  const match = cleaned.match(/\b([A-Z]{1,2})\s*([0-9]{1,4})\s*([A-Z]{1,3})\b/);
  if (match) {
    return {
      formatted: `${match[1]} ${match[2]} ${match[3]}`,
      compact: `${match[1]}${match[2]}${match[3]}`,
    };
  }

  return {
    formatted: cleaned.replace(/\s+/g, ' '),
    compact: cleaned.replace(/\s+/g, ''),
  };
}

function parseIntRupiah(val: unknown): number {
  if (typeof val === 'number' && Number.isFinite(val)) {
    return Math.max(0, Math.round(val));
  }
  const str = String(val ?? '').trim();
  if (!str) return 0;
  // Remove "Rp", spaces, thousand separators (dots/commas)
  const digits = str.replace(/[^0-9]/g, '');
  return digits ? Number(digits) : 0;
}

function parseVolumeLiter(val: unknown): number {
  if (typeof val === 'number' && Number.isFinite(val)) {
    return Math.max(0, Number(val.toFixed(3)));
  }
  const str = String(val ?? '')
    .trim()
    .replace(',', '.')
    .replace(/[^0-9.]/g, '');
  const n = Number(str);
  return Number.isFinite(n) && n > 0 ? Number(n.toFixed(3)) : 0;
}

function normalizeSpbuNumber(raw: unknown): string {
  const str = String(raw ?? '').trim();
  if (!str) return '';
  // Keep digits and optional dot formatting clean (e.g. 4557132 or 44.571.01)
  const digitsOnly = str.replace(/[^0-9]/g, '');
  if (digitsOnly.length >= 6 && digitsOnly.length <= 9) {
    return digitsOnly;
  }
  return str;
}

function normalizeDateTime(
  waktuRaw: unknown,
  tanggalRaw: unknown,
  jamRaw: unknown
): { waktu_tanggal: string; tanggal: string; jam: string } {
  const waktu = String(waktuRaw ?? '').trim();
  const tgl = String(tanggalRaw ?? '').trim();
  const jamInput = String(jamRaw ?? '').trim();

  let isoDate = '';
  let timeStr = '';

  // Prioritize Indonesian DD/MM/YYYY or DD-MM-YYYY pattern from waktu_tanggal first
  const dmyMatch =
    waktu.match(/\b(\d{1,2})[/-](\d{1,2})[/-](20\d{2})\b/) ||
    tgl.match(/\b(\d{1,2})[/-](\d{1,2})[/-](20\d{2})\b/);
  const ymdMatch =
    tgl.match(/\b(20\d{2})[/-](\d{1,2})[/-](\d{1,2})\b/) ||
    waktu.match(/\b(20\d{2})[/-](\d{1,2})[/-](\d{1,2})\b/);

  if (dmyMatch) {
    const day = Number(dmyMatch[1]);
    const month = Number(dmyMatch[2]);
    const year = dmyMatch[3];
    if (month >= 1 && month <= 12 && day >= 1 && day <= 31) {
      isoDate = `${year}-${String(month).padStart(2, '0')}-${String(day).padStart(2, '0')}`;
    }
  }
  if (!isoDate && ymdMatch) {
    isoDate = `${ymdMatch[1]}-${String(Number(ymdMatch[2])).padStart(2, '0')}-${String(Number(ymdMatch[3])).padStart(2, '0')}`;
  }

  const timeMatch =
    waktu.match(/\b(\d{1,2}:\d{2}(?::\d{2})?)\b/) ||
    jamInput.match(/\b(\d{1,2}:\d{2}(?::\d{2})?)\b/);
  if (timeMatch) {
    timeStr = timeMatch[1];
  }

  let formattedWaktu = waktu;
  if (!formattedWaktu && isoDate) {
    const [y, m, d] = isoDate.split('-');
    formattedWaktu = timeStr ? `${d}/${m}/${y} ${timeStr}` : `${d}/${m}/${y}`;
  }

  return {
    waktu_tanggal: formattedWaktu,
    tanggal: isoDate,
    jam: timeStr,
  };
}

function normalizeReceiptResponse(raw: Record<string, unknown>) {
  const nomor_spbu = normalizeSpbuNumber(raw.nomor_spbu);
  const lokasi_spbu = String(raw.lokasi_spbu ?? '')
    .replace(/\s+/g, ' ')
    .trim();

  const dt = normalizeDateTime(raw.waktu_tanggal, raw.tanggal, raw.jam);
  const no_transaksi = String(raw.no_transaksi ?? '').trim();
  const shift = String(raw.shift ?? '').trim();
  const pulau_pompa = String(raw.pulau_pompa ?? '').trim();
  const nama_produk = String(raw.nama_produk ?? '')
    .replace(/\s+/g, ' ')
    .trim()
    .toUpperCase();

  const harga_per_liter = parseIntRupiah(raw.harga_per_liter);
  let volume_liter = parseVolumeLiter(raw.volume_liter);
  const total_harga = parseIntRupiah(raw.total_harga);

  // Safeguard: if volume was parsed without decimal (e.g., 40660 instead of 40.66)
  if (harga_per_liter > 0 && total_harga > 0 && volume_liter > 500) {
    const div1000 = Number((volume_liter / 1000).toFixed(3));
    const est1000 = Math.round(harga_per_liter * div1000);
    if (Math.abs(est1000 - total_harga) <= Math.max(500, total_harga * 0.02)) {
      volume_liter = div1000;
    }
  }

  const plate = normalizePlate(raw.plat_nomor);
  const operator = String(raw.operator ?? '').trim();
  const instansi_pelanggan = String(raw.instansi_pelanggan ?? '')
    .replace(/\s+/g, ' ')
    .trim();

  const confidenceRaw = String(raw.confidence ?? 'sedang').toLowerCase();
  const confidence =
    confidenceRaw === 'tinggi' || confidenceRaw === 'rendah'
      ? confidenceRaw
      : 'sedang';

  let validasi_hitungan = {
    sesuai: false,
    estimasi_hitung: 0,
    selisih: 0,
    keterangan: 'Data harga/liter, volume, atau total belum lengkap.',
  };

  if (harga_per_liter > 0 && volume_liter > 0 && total_harga > 0) {
    const estimasi = Math.round(harga_per_liter * volume_liter);
    const selisih = Math.abs(estimasi - total_harga);
    const tolerance = Math.max(500, Math.round(total_harga * 0.01));
    const sesuai = selisih <= tolerance;
    validasi_hitungan = {
      sesuai,
      estimasi_hitung: estimasi,
      selisih,
      keterangan: sesuai
        ? `Cocok (${volume_liter.toLocaleString('id-ID', { minimumFractionDigits: 2, maximumFractionDigits: 3 })} L × Rp ${harga_per_liter.toLocaleString('id-ID')} = Rp ${estimasi.toLocaleString('id-ID')})`
        : `Selisih Rp ${selisih.toLocaleString('id-ID')} (hitungan: Rp ${estimasi.toLocaleString('id-ID')} vs struk: Rp ${total_harga.toLocaleString('id-ID')})`,
    };
  }

  return {
    nomor_spbu,
    lokasi_spbu,
    waktu_tanggal: dt.waktu_tanggal,
    tanggal: dt.tanggal,
    jam: dt.jam,
    no_transaksi,
    shift,
    pulau_pompa,
    nama_produk,
    harga_per_liter,
    volume_liter,
    total_harga,
    operator,
    instansi_pelanggan,
    plat_nomor: plate.formatted,
    plat_nomor_raw: plate.compact,
    confidence,
    catatan: String(raw.catatan ?? '').trim(),
    validasi_hitungan,
  };
}

const RECEIPT_SCHEMA = {
  type: 'object',
  properties: {
    nomor_spbu: {
      type: 'string',
      description:
        'Nomor identitas/kode SPBU (biasanya 7 digit di bawah logo Pertamina/SPBU, contoh: 4557132 atau 44.571.01).',
    },
    lokasi_spbu: {
      type: 'string',
      description:
        'Nama SPBU dan alamat lokasi di header struk, gabungkan dengan koma bila multi-baris (contoh: SPBU UNS, Jl. Ir. Sutami 36A).',
    },
    waktu_tanggal: {
      type: 'string',
      description:
        'Tanggal dan waktu transaksi persis seperti di struk (contoh: 25/10/2026 17:16:04).',
    },
    tanggal: {
      type: 'string',
      description:
        'Tanggal transaksi dalam format ISO YYYY-MM-DD (contoh: 2026-10-25). Perhatikan format Indonesia DD/MM/YYYY.',
    },
    jam: {
      type: 'string',
      description: 'Jam transaksi dalam format HH:MM:SS (contoh: 17:16:04).',
    },
    no_transaksi: {
      type: 'string',
      description:
        'Nomor transaksi lengkap pada baris No. Trans / Receipt No tanpa memotong digit (contoh: 416905).',
    },
    shift: {
      type: 'string',
      description: 'Nomor shift jika tertera (contoh: 2).',
    },
    pulau_pompa: {
      type: 'string',
      description: 'Nomor pulau/pompa jika tertera (contoh: 2).',
    },
    nama_produk: {
      type: 'string',
      description:
        'Nama produk BBM yang dibeli pada blok transaksi utama (contoh: PERTAMAX, PERTALITE, DEXLITE, PERTAMINA DEX, BIOSOLAR). Abaikan teks subsidi di footer.',
    },
    harga_per_liter: {
      type: 'integer',
      description:
        'Harga satuan per liter dalam angka bulat Rupiah dari baris Harga/Liter (contoh: 15950). Abaikan harga subsidi di catatan kaki bawah.',
    },
    volume_liter: {
      type: 'number',
      description:
        'Volume pengisian dalam satuan liter berupa angka desimal (contoh: 40.660 atau 28.08).',
    },
    total_harga: {
      type: 'integer',
      description:
        'Total harga pembayaran transaksi utama dalam angka bulat Rupiah dari baris Total Harga (contoh: 648527).',
    },
    operator: {
      type: 'string',
      description: 'Nama operator SPBU jika tercetak (contoh: TRI MARJONO).',
    },
    instansi_pelanggan: {
      type: 'string',
      description:
        'Nama instansi/pelanggan jika tercetak pada bagian customer card (contoh: UNIVERSITAS SEBELAS MARET - KANTOR PUS).',
    },
    plat_nomor: {
      type: 'string',
      description:
        'Plat nomor kendaraan Indonesia pada struk (1-2 huruf depan, 1-4 angka, 1-3 huruf belakang, contoh: AD1150XA atau AD7741A). Abaikan angka ID setelah tanda garis miring seperti / 314131.',
    },
    confidence: {
      type: 'string',
      description: 'tinggi, sedang, atau rendah berdasarkan keterbacaan struk.',
    },
    catatan: {
      type: 'string',
      description: 'Catatan singkat jika ada bagian yang buram atau terpotong.',
    },
  },
  required: [
    'nomor_spbu',
    'lokasi_spbu',
    'waktu_tanggal',
    'tanggal',
    'no_transaksi',
    'nama_produk',
    'harga_per_liter',
    'volume_liter',
    'total_harga',
    'plat_nomor',
    'confidence',
  ],
};

const MEMO_SCHEMA = {
  type: 'object',
  properties: {
    nomor_ajuan: {
      type: 'string',
      description:
        'Nomor ajuan atau nomor surat dinas resmi (contoh: 144724/P-169/2026 atau 412/UN27.11/TU/2026). Abaikan nomor halaman.',
    },
    unit_kerja: {
      type: 'string',
      description: 'Nama unit kerja / fakultas / biro pengaju memo.',
    },
    tanggal_memo: {
      type: 'string',
      description: 'Tanggal memo dalam format YYYY-MM-DD jika tertera.',
    },
    perihal: {
      type: 'string',
      description: 'Ringkasan perihal memo dinas.',
    },
    nominal_anggaran: {
      type: 'integer',
      description: 'Nominal anggaran atau pencairan dana BBM jika tertera (0 jika tidak ada).',
    },
    confidence: {
      type: 'string',
      description: 'tinggi, sedang, atau rendah.',
    },
    catatan: {
      type: 'string',
      description: 'Catatan pembacaan.',
    },
  },
  required: ['nomor_ajuan', 'unit_kerja', 'confidence'],
};

function sanitizeJsonText(input: string): string {
  // 1. Strip markdown code fences if present
  let text = input.trim();
  const fenceMatch = text.match(/```(?:json)?\s*([\s\S]*?)```/i);
  if (fenceMatch) {
    text = fenceMatch[1].trim();
  }

  // 2. Locate the first '{' and extract balanced JSON object
  const startIdx = text.indexOf('{');
  if (startIdx > 0) {
    text = text.slice(startIdx);
  }

  // Walk characters to:
  // - escape raw control chars inside strings
  // - find matching closing '}' for the root object
  // - strip trailing commas before '}' or ']'
  let inString = false;
  let escaped = false;
  let depth = 0;
  let rootEnd = -1;
  let cleaned = '';

  for (let i = 0; i < text.length; i++) {
    const ch = text[i];

    if (inString) {
      if (escaped) {
        cleaned += ch;
        escaped = false;
        continue;
      }
      if (ch === '\\') {
        cleaned += ch;
        escaped = true;
        continue;
      }
      if (ch === '"') {
        inString = false;
        cleaned += ch;
        continue;
      }
      if (ch === '\n') {
        cleaned += '\\n';
        continue;
      }
      if (ch === '\r') {
        cleaned += '\\r';
        continue;
      }
      if (ch === '\t') {
        cleaned += '\\t';
        continue;
      }
      cleaned += ch;
      continue;
    }

    if (ch === '"') {
      inString = true;
      cleaned += ch;
      continue;
    }

    if (ch === '{') {
      depth++;
      cleaned += ch;
      continue;
    }

    if (ch === '}') {
      depth--;
      cleaned += ch;
      if (depth === 0) {
        rootEnd = cleaned.length;
        break;
      }
      continue;
    }

    cleaned += ch;
  }

  if (rootEnd > 0) {
    cleaned = cleaned.slice(0, rootEnd);
  }

  // Remove trailing commas before '}' or ']' outside string literals
  let noTrailingCommas = '';
  inString = false;
  escaped = false;
  for (let i = 0; i < cleaned.length; i++) {
    const ch = cleaned[i];
    if (inString) {
      noTrailingCommas += ch;
      if (escaped) escaped = false;
      else if (ch === '\\') escaped = true;
      else if (ch === '"') inString = false;
      continue;
    }
    if (ch === '"') {
      inString = true;
      noTrailingCommas += ch;
      continue;
    }
    if (ch === ',') {
      let j = i + 1;
      while (j < cleaned.length && /\s/.test(cleaned[j])) j++;
      if (cleaned[j] === '}' || cleaned[j] === ']') {
        continue;
      }
    }
    noTrailingCommas += ch;
  }

  return noTrailingCommas.trim();
}

function parseModelJson(rawText: string): Record<string, unknown> {
  const trimmed = rawText.trim();
  if (!trimmed) {
    throw new SyntaxError('Empty JSON response from AI model');
  }
  try {
    const parsed = JSON.parse(trimmed);
    if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
      return parsed as Record<string, unknown>;
    }
  } catch {
    // Fall through to sanitized parse
  }

  const sanitized = sanitizeJsonText(trimmed);
  const parsed = JSON.parse(sanitized);
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw new SyntaxError('Parsed AI response is not a JSON object');
  }
  return parsed as Record<string, unknown>;
}

function getErrorStatus(err: unknown): number | undefined {
  const obj = err as { status?: number; statusCode?: number; cause?: { statusCode?: number } };
  return obj?.status ?? obj?.statusCode ?? obj?.cause?.statusCode;
}

function isTransientGeminiError(err: unknown): boolean {
  const msg = String((err as { message?: string })?.message ?? err ?? '');
  const status = getErrorStatus(err);
  return (
    err instanceof SyntaxError ||
    status === 429 ||
    status === 503 ||
    status === 500 ||
    /429|503|500|service_unavailable|high demand|timeout|network|ECONNRESET|JSON/i.test(msg)
  );
}

async function callGeminiWithRetry<T>(fn: () => Promise<T>, maxRetries = 2): Promise<T> {
  let lastErr: unknown;
  for (let attempt = 0; attempt <= maxRetries; attempt++) {
    try {
      return await fn();
    } catch (err: unknown) {
      lastErr = err;
      if (!isTransientGeminiError(err) || attempt === maxRetries) {
        throw err;
      }
      await new Promise((r) => setTimeout(r, 800 * (attempt + 1)));
    }
  }
  throw lastErr;
}

function isAllowedDriveHost(hostname: string): boolean {
  const host = hostname.toLowerCase();
  return (
    host === 'drive.google.com' ||
    host === 'docs.google.com' ||
    host === 'drive.usercontent.google.com' ||
    host.endsWith('.googleusercontent.com')
  );
}

async function fetchDriveDocumentServerSide(
  fileId: string
): Promise<{ mimeType: string; base64: string } | null> {
  if (!/^[A-Za-z0-9_-]{10,120}$/.test(fileId)) {
    return null;
  }

  const candidateUrls = [
    `https://lh3.googleusercontent.com/d/${encodeURIComponent(fileId)}=w2000`,
    `https://drive.google.com/uc?export=download&id=${encodeURIComponent(fileId)}`,
  ];

  for (const startUrl of candidateUrls) {
    try {
      let currentUrl = startUrl;
      let response: Response | null = null;

      for (let hop = 0; hop < 4; hop++) {
        const parsedUrl = new URL(currentUrl);
        if (parsedUrl.protocol !== 'https:' || !isAllowedDriveHost(parsedUrl.hostname)) {
          response = null;
          break;
        }
        const res = await fetch(currentUrl, {
          redirect: 'manual',
          signal: AbortSignal.timeout(10000),
        });
        if (res.status >= 300 && res.status < 400) {
          const location = res.headers.get('location');
          if (!location) break;
          currentUrl = new URL(location, currentUrl).toString();
          continue;
        }
        response = res;
        break;
      }

      if (!response || !response.ok) continue;

      const ct = (response.headers.get('content-type') || '').split(';')[0].trim().toLowerCase();
      const normalizedCt = ct === 'image/jpg' ? 'image/jpeg' : ct;
      if (!ALLOWED_MIME_TYPES.has(normalizedCt)) continue;

      const arr = await response.arrayBuffer();
      if (arr.byteLength < 256 || arr.byteLength > 12 * 1024 * 1024) continue;

      return {
        mimeType: normalizedCt,
        base64: Buffer.from(arr).toString('base64'),
      };
    } catch {
      // Try next Drive endpoint
    }
  }

  return null;
}

interface StoredAdminAuth {
  salt: string;
  hash: string;
  tokenVersion: number;
  updatedAt: string;
}

const loginAttempts = new Map<string, { count: number; resetAt: number }>();

function checkRateLimit(key: string): boolean {
  const now = Date.now();
  const entry = loginAttempts.get(key);
  if (!entry || now > entry.resetAt) {
    loginAttempts.set(key, { count: 0, resetAt: now + 5 * 60 * 1000 });
    return true;
  }
  return entry.count < 10;
}

function recordFailedAttempt(key: string): void {
  const now = Date.now();
  const entry = loginAttempts.get(key);
  if (!entry || now > entry.resetAt) {
    loginAttempts.set(key, { count: 1, resetAt: now + 5 * 60 * 1000 });
  } else {
    entry.count += 1;
  }
}

function clearFailedAttempts(key: string): void {
  loginAttempts.delete(key);
}

function getEnvAdminPasscode(): string {
  return String(process.env.ADMIN_PASSCODE ?? '').trim();
}

function readStoredAdminAuth(): StoredAdminAuth | null {
  try {
    if (!fs.existsSync(ADMIN_AUTH_FILE)) return null;
    const raw = fs.readFileSync(ADMIN_AUTH_FILE, 'utf8');
    const parsed = JSON.parse(raw) as Partial<StoredAdminAuth>;
    if (
      parsed &&
      typeof parsed.salt === 'string' &&
      typeof parsed.hash === 'string' &&
      typeof parsed.tokenVersion === 'number'
    ) {
      return {
        salt: parsed.salt,
        hash: parsed.hash,
        tokenVersion: parsed.tokenVersion,
        updatedAt: String(parsed.updatedAt || ''),
      };
    }
    return null;
  } catch {
    return null;
  }
}

function writeStoredAdminAuth(record: StoredAdminAuth, exclusive = false): void {
  if (!fs.existsSync(ADMIN_DATA_DIR)) {
    fs.mkdirSync(ADMIN_DATA_DIR, { recursive: true });
  }
  fs.writeFileSync(ADMIN_AUTH_FILE, JSON.stringify(record, null, 2), {
    encoding: 'utf8',
    mode: 0o600,
    flag: exclusive ? 'wx' : 'w',
  });
}

function scryptHashPassword(password: string, saltHex?: string): Promise<{ salt: string; hash: string }> {
  const salt = saltHex || crypto.randomBytes(16).toString('hex');
  return new Promise((resolve, reject) => {
    crypto.scrypt(password, salt, 64, { N: 16384, r: 8, p: 1 }, (err, derivedKey) => {
      if (err) return reject(err);
      resolve({ salt, hash: derivedKey.toString('hex') });
    });
  });
}

async function verifyScryptPassword(password: string, salt: string, expectedHashHex: string): Promise<boolean> {
  const { hash } = await scryptHashPassword(password, salt);
  const actualBuf = Buffer.from(hash, 'hex');
  const expectedBuf = Buffer.from(expectedHashHex, 'hex');
  if (actualBuf.length !== expectedBuf.length) return false;
  return crypto.timingSafeEqual(actualBuf, expectedBuf);
}

function constantTimeStringEqual(a: string, b: string): boolean {
  const digestA = crypto.createHash('sha256').update(a, 'utf8').digest();
  const digestB = crypto.createHash('sha256').update(b, 'utf8').digest();
  return crypto.timingSafeEqual(digestA, digestB);
}

function getActiveTokenVersion(): number {
  if (getEnvAdminPasscode()) return 0;
  return readStoredAdminAuth()?.tokenVersion ?? 1;
}

function issueAdminToken(tokenVersion: number): string {
  const now = Date.now();
  const payload = Buffer.from(
    JSON.stringify({
      role: 'admin',
      v: tokenVersion,
      iat: now,
      exp: now + ADMIN_TOKEN_TTL_MS,
    }),
    'utf8'
  ).toString('base64url');
  const sig = crypto.createHmac('sha256', SESSION_SIGNING_KEY).update(payload).digest('base64url');
  return `${payload}.${sig}`;
}

function verifyAdminBearerHeader(authHeader: unknown): boolean {
  if (typeof authHeader !== 'string' || !authHeader.startsWith('Bearer ')) return false;
  const token = authHeader.slice(7).trim();
  const parts = token.split('.');
  if (parts.length !== 2) return false;
  const [payloadB64, sigB64] = parts;
  const expectedSig = crypto.createHmac('sha256', SESSION_SIGNING_KEY).update(payloadB64).digest('base64url');
  const sigBuf = Buffer.from(sigB64, 'utf8');
  const expectedBuf = Buffer.from(expectedSig, 'utf8');
  if (sigBuf.length !== expectedBuf.length || !crypto.timingSafeEqual(sigBuf, expectedBuf)) {
    return false;
  }
  try {
    const decoded = JSON.parse(Buffer.from(payloadB64, 'base64url').toString('utf8')) as {
      role?: string;
      v?: number;
      exp?: number;
    };
    if (decoded.role !== 'admin' || typeof decoded.exp !== 'number' || Date.now() > decoded.exp) {
      return false;
    }
    return decoded.v === getActiveTokenVersion();
  } catch {
    return false;
  }
}

function validatePasswordStrength(pw: unknown): string | null {
  if (typeof pw !== 'string') return 'Password harus berupa teks.';
  if (pw.length < 6) return 'Password minimal 6 karakter.';
  if (pw.length > 128) return 'Password maksimal 128 karakter.';
  return null;
}

async function startServer() {
  const app = express();
  app.set('trust proxy', true);
  app.use(express.json({ limit: '15mb' }));

  app.get('/api/health', (_req, res) => {
    res.json({
      ok: true,
      model: MODEL_NAME,
      backupModel: BACKUP_MODEL_NAME,
      models: Array.from(VALID_GEMINI_MODELS),
      geminiConfigured: Boolean(process.env.GEMINI_API_KEY),
    });
  });

  app.get('/api/admin/status', (req, res) => {
    const envManaged = Boolean(getEnvAdminPasscode());
    const stored = envManaged ? null : readStoredAdminAuth();
    const configured = envManaged || Boolean(stored);
    const authenticated = configured && verifyAdminBearerHeader(req.headers.authorization);
    res.json({ ok: true, configured, envManaged, authenticated });
  });

  app.post('/api/admin/setup', async (req, res) => {
    try {
      if (getEnvAdminPasscode() || readStoredAdminAuth()) {
        res.status(403).json({
          ok: false,
          error: 'Password admin sudah dikonfigurasi. Gunakan login Mode Admin atau fitur Ganti Password.',
        });
        return;
      }

      const { newPassword } = req.body ?? {};
      const pwErr = validatePasswordStrength(newPassword);
      if (pwErr) {
        res.status(400).json({ ok: false, error: pwErr });
        return;
      }

      const { salt, hash } = await scryptHashPassword(newPassword as string);
      const record: StoredAdminAuth = {
        salt,
        hash,
        tokenVersion: 1,
        updatedAt: new Date().toISOString(),
      };

      try {
        writeStoredAdminAuth(record, true);
      } catch (err: unknown) {
        if ((err as { code?: string })?.code === 'EEXIST') {
          res.status(403).json({
            ok: false,
            error: 'Password admin sudah diatur sebelumnya.',
          });
          return;
        }
        throw err;
      }

      const token = issueAdminToken(record.tokenVersion);
      res.status(201).json({ ok: true, token, envManaged: false });
    } catch (err) {
      console.error('Error on /api/admin/setup:', err);
      res.status(500).json({ ok: false, error: 'Gagal menyimpan password admin awal.' });
    }
  });

  app.post('/api/admin/login', async (req, res) => {
    try {
      const clientKey = req.ip || 'unknown';
      if (!checkRateLimit(clientKey)) {
        res.status(429).json({
          ok: false,
          error: 'Terlalu banyak percobaan login gagal. Coba lagi dalam beberapa menit.',
        });
        return;
      }

      const { password } = req.body ?? {};
      if (typeof password !== 'string' || !password) {
        res.status(400).json({ ok: false, error: 'Password wajib diisi.' });
        return;
      }

      const envPasscode = getEnvAdminPasscode();
      if (envPasscode) {
        if (!constantTimeStringEqual(password, envPasscode)) {
          recordFailedAttempt(clientKey);
          res.status(401).json({ ok: false, error: 'Password tidak sesuai.' });
          return;
        }
        clearFailedAttempts(clientKey);
        res.json({ ok: true, token: issueAdminToken(0), envManaged: true });
        return;
      }

      const stored = readStoredAdminAuth();
      if (!stored) {
        res.status(409).json({
          ok: false,
          needsSetup: true,
          error: 'Password admin belum diatur. Silakan buat password admin terlebih dahulu.',
        });
        return;
      }

      const valid = await verifyScryptPassword(password, stored.salt, stored.hash);
      if (!valid) {
        recordFailedAttempt(clientKey);
        res.status(401).json({ ok: false, error: 'Password tidak sesuai.' });
        return;
      }

      clearFailedAttempts(clientKey);
      res.json({ ok: true, token: issueAdminToken(stored.tokenVersion), envManaged: false });
    } catch (err) {
      console.error('Error on /api/admin/login:', err);
      res.status(500).json({ ok: false, error: 'Gagal memverifikasi login admin.' });
    }
  });

  app.post('/api/admin/change-password', async (req, res) => {
    try {
      if (!verifyAdminBearerHeader(req.headers.authorization)) {
        res.status(401).json({
          ok: false,
          error: 'Sesi Mode Admin tidak valid atau telah berakhir. Silakan login ulang.',
        });
        return;
      }

      if (getEnvAdminPasscode()) {
        res.status(403).json({
          ok: false,
          envManaged: true,
          error: 'Password admin dikelola melalui variabel lingkungan ADMIN_PASSCODE di Settings > Secrets.',
        });
        return;
      }

      const clientKey = `chg:${req.ip || 'unknown'}`;
      if (!checkRateLimit(clientKey)) {
        res.status(429).json({
          ok: false,
          error: 'Terlalu banyak percobaan gagal. Coba lagi beberapa menit lagi.',
        });
        return;
      }

      const { currentPassword, newPassword } = req.body ?? {};
      if (typeof currentPassword !== 'string' || !currentPassword) {
        res.status(400).json({ ok: false, error: 'Password saat ini wajib diisi.' });
        return;
      }

      const pwErr = validatePasswordStrength(newPassword);
      if (pwErr) {
        res.status(400).json({ ok: false, error: pwErr });
        return;
      }

      if (currentPassword === newPassword) {
        res.status(400).json({
          ok: false,
          error: 'Password baru harus berbeda dari password saat ini.',
        });
        return;
      }

      const stored = readStoredAdminAuth();
      if (!stored) {
        res.status(409).json({
          ok: false,
          needsSetup: true,
          error: 'Password admin belum diatur.',
        });
        return;
      }

      const validCurrent = await verifyScryptPassword(currentPassword, stored.salt, stored.hash);
      if (!validCurrent) {
        recordFailedAttempt(clientKey);
        res.status(401).json({ ok: false, error: 'Password saat ini tidak sesuai.' });
        return;
      }

      clearFailedAttempts(clientKey);
      const { salt, hash } = await scryptHashPassword(newPassword as string);
      const nextRecord: StoredAdminAuth = {
        salt,
        hash,
        tokenVersion: stored.tokenVersion + 1,
        updatedAt: new Date().toISOString(),
      };
      writeStoredAdminAuth(nextRecord, false);

      const nextToken = issueAdminToken(nextRecord.tokenVersion);
      res.json({
        ok: true,
        token: nextToken,
        updatedAt: nextRecord.updatedAt,
      });
    } catch (err) {
      console.error('Error on /api/admin/change-password:', err);
      res.status(500).json({ ok: false, error: 'Gagal memperbarui password admin.' });
    }
  });

  app.post('/api/scan', async (req, res) => {
    try {
      const {
        type = 'receipt',
        mimeType,
        data,
        fileId,
        model: requestedModel,
        thinkingLevel: requestedThinking,
      } = req.body ?? {};

      let normalizedMime =
        typeof mimeType === 'string'
          ? (mimeType.toLowerCase().trim() === 'image/jpg' ? 'image/jpeg' : mimeType.toLowerCase().trim())
          : '';
      let base64Clean =
        typeof data === 'string' ? (data.includes(',') ? data.split(',')[1] : data).trim() : '';

      if (!base64Clean && typeof fileId === 'string' && fileId.trim()) {
        const fetched = await fetchDriveDocumentServerSide(fileId.trim());
        if (fetched) {
          normalizedMime = fetched.mimeType;
          base64Clean = fetched.base64;
        }
      }

      if (!normalizedMime) {
        res.status(400).json({ ok: false, error: 'Parameter mimeType wajib diisi.' });
        return;
      }

      if (!ALLOWED_MIME_TYPES.has(normalizedMime)) {
        res.status(400).json({
          ok: false,
          error: `Tipe file "${normalizedMime}" tidak didukung. Gunakan JPG, PNG, WEBP, atau PDF.`,
        });
        return;
      }

      if (!base64Clean || base64Clean.length < 32) {
        res.status(400).json({
          ok: false,
          error: 'Data dokumen tidak ditemukan atau tidak dapat diambil dari lampiran.',
        });
        return;
      }

      const ai = getGeminiClient();
      const isMemo = type === 'memo';

      const primaryModel =
        typeof requestedModel === 'string' && VALID_GEMINI_MODELS.has(requestedModel.trim())
          ? requestedModel.trim()
          : MODEL_NAME;
      const requestedLevel =
        typeof requestedThinking === 'string' && VALID_THINKING_LEVELS.has(requestedThinking.trim())
          ? (requestedThinking.trim() as 'low' | 'medium' | 'high')
          : 'medium';

      const systemInstruction = isMemo
        ? 'Anda adalah asisten administrasi kendaraan dinas Universitas Sebelas Maret (UNS). Baca dokumen memo dinas / nota pencairan dengan presisi tinggi. Pastikan tidak tertukar antara nomor surat/ajuan dengan nomor halaman.'
        : 'Anda adalah sistem OCR & ekstraksi data struk SPBU Indonesia (Pertamina, Shell, BP, Vivo, AKR) untuk SPJ kendaraan dinas UNS. Baca setiap baris angka dan karakter dengan sangat teliti. Aturan penting: (1) Ambil Nama Produk, Harga/Liter, Volume, dan Total Harga HANYA dari blok transaksi utama — JANGAN pernah mengambil harga pembanding subsidi Biosolar/Pertalite di catatan kaki bagian bawah struk; (2) Untuk plat nomor kendaraan (contoh: AD1150XA, AD7741A, AD 1024 XA), ambil hanya kode plat nomor kendaraan dan abaikan ID pelanggan/odometer setelah garis miring seperti "/ 314131"; (3) Pastikan nomor SPBU (misal 4557132), lokasi SPBU (misal SPBU UNS, Jl. Ir. Sutami 36A), dan nomor transaksi terbaca utuh tanpa memotong digit; (4) Tanggal struk Indonesia menggunakan format DD/MM/YYYY.';

      const promptText = isMemo
        ? 'Ekstrak nomor ajuan/surat memo, unit kerja pengaju, tanggal memo (YYYY-MM-DD), perihal, dan nominal anggaran dari dokumen berikut.'
        : 'Ekstrak seluruh detail struk BBM SPBU pada gambar/dokumen ini: nomor SPBU, lokasi SPBU, waktu & tanggal (format Indonesia DD/MM/YYYY), nomor transaksi, shift, pompa, nama produk BBM, harga per liter, volume (liter), total harga, operator, instansi pelanggan, dan plat nomor kendaraan.';

      const mediaPart =
        normalizedMime === 'application/pdf'
          ? {
              type: 'document' as const,
              mime_type: normalizedMime,
              data: base64Clean,
            }
          : {
              type: 'image' as const,
              mime_type: normalizedMime,
              data: base64Clean,
            };

      const runModelInteraction = async (modelToUse: string, level: 'low' | 'medium' | 'high') => {
        const effectiveLevel = modelToUse === BACKUP_MODEL_NAME && level === 'high' ? 'medium' : level;
        const interaction = await ai.interactions.create({
          model: modelToUse,
          system_instruction: systemInstruction,
          input: [mediaPart, { type: 'text', text: promptText }],
          generation_config: {
            thinking_level: effectiveLevel,
          },
          response_format: {
            type: 'text',
            mime_type: 'application/json',
            schema: isMemo ? MEMO_SCHEMA : RECEIPT_SCHEMA,
          },
          store: false,
        });

        const rawText = (interaction.output_text ?? '').trim();
        return parseModelJson(rawText);
      };

      let usedModel = primaryModel;
      let parsed: Record<string, unknown>;

      try {
        parsed = await callGeminiWithRetry(() => runModelInteraction(primaryModel, requestedLevel), 2);
      } catch (primaryErr: unknown) {
        if (primaryModel !== BACKUP_MODEL_NAME && isTransientGeminiError(primaryErr)) {
          console.warn(
            `Model ${primaryModel} mengalami gangguan sementara, beralih ke model Gemini cadangan ${BACKUP_MODEL_NAME}.`
          );
          usedModel = BACKUP_MODEL_NAME;
          parsed = await callGeminiWithRetry(
            () => runModelInteraction(BACKUP_MODEL_NAME, requestedLevel),
            1
          );
        } else {
          throw primaryErr;
        }
      }

      const result = isMemo ? parsed : normalizeReceiptResponse(parsed);

      res.json({
        ok: true,
        type: isMemo ? 'memo' : 'receipt',
        model: usedModel,
        result,
      });
    } catch (err: unknown) {
      console.error('Error on /api/scan:', err);
      const isJsonErr = err instanceof SyntaxError;
      const status = getErrorStatus(err);
      const rawMsg = (err as { message?: string })?.message || '';
      let message = rawMsg || 'Terjadi kesalahan saat memindai dokumen dengan Gemini AI.';
      if (isJsonErr) {
        message = 'Format respons Gemini AI belum terbaca dengan sempurna. Silakan coba pindai ulang.';
      } else if (status === 400 || status === 403 || /API_KEY_INVALID|PERMISSION_DENIED/i.test(rawMsg)) {
        message = 'API Key Gemini tidak valid atau belum memiliki akses. Periksa pengaturan di Settings > Secrets.';
      } else if (status === 429) {
        message = 'Kuota permintaan Gemini AI sedang penuh. Tunggu sebentar lalu coba lagi.';
      } else if (status === 503) {
        message = 'Layanan Gemini AI sedang padat sementara. Silakan coba pindai ulang beberapa detik lagi.';
      }
      res.status(isJsonErr ? 502 : status && status >= 400 && status < 600 ? status : 500).json({
        ok: false,
        error: message,
      });
    }
  });

  if (process.env.NODE_ENV !== 'production') {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(__dirname, 'dist');
    app.use(express.static(distPath));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`SIMKENDIS server listening on http://0.0.0.0:${PORT}`);
  });
}

startServer();
