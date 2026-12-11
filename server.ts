import express from 'express';
import path from 'path';
import { fileURLToPath } from 'url';
import dotenv from 'dotenv';
import { GoogleGenAI, Type, ThinkingLevel } from '@google/genai';
import { createServer as createViteServer } from 'vite';

dotenv.config();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT || 3000);
const MODEL_NAME = 'gemini-4-hydrogen';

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
  type: Type.OBJECT,
  properties: {
    nomor_spbu: {
      type: Type.STRING,
      description:
        'Nomor identitas/kode SPBU (biasanya 7 digit di bawah logo Pertamina/SPBU, contoh: 4557132 atau 44.571.01).',
    },
    lokasi_spbu: {
      type: Type.STRING,
      description:
        'Nama SPBU dan alamat lokasi di header struk, gabungkan dengan koma bila multi-baris (contoh: SPBU UNS, Jl. Ir. Sutami 36A).',
    },
    waktu_tanggal: {
      type: Type.STRING,
      description:
        'Tanggal dan waktu transaksi persis seperti di struk (contoh: 25/10/2026 17:16:04).',
    },
    tanggal: {
      type: Type.STRING,
      description:
        'Tanggal transaksi dalam format ISO YYYY-MM-DD (contoh: 2026-10-25). Perhatikan format Indonesia DD/MM/YYYY.',
    },
    jam: {
      type: Type.STRING,
      description: 'Jam transaksi dalam format HH:MM:SS (contoh: 17:16:04).',
    },
    no_transaksi: {
      type: Type.STRING,
      description:
        'Nomor transaksi lengkap pada baris No. Trans / Receipt No tanpa memotong digit (contoh: 416905).',
    },
    shift: {
      type: Type.STRING,
      description: 'Nomor shift jika tertera (contoh: 2).',
    },
    pulau_pompa: {
      type: Type.STRING,
      description: 'Nomor pulau/pompa jika tertera (contoh: 2).',
    },
    nama_produk: {
      type: Type.STRING,
      description:
        'Nama produk BBM yang dibeli pada blok transaksi utama (contoh: PERTAMAX, PERTALITE, DEXLITE, PERTAMINA DEX, BIOSOLAR). Abaikan teks subsidi di footer.',
    },
    harga_per_liter: {
      type: Type.INTEGER,
      description:
        'Harga satuan per liter dalam angka bulat Rupiah dari baris Harga/Liter (contoh: 15950). Abaikan harga subsidi di catatan kaki bawah.',
    },
    volume_liter: {
      type: Type.NUMBER,
      description:
        'Volume pengisian dalam satuan liter berupa angka desimal (contoh: 40.660 atau 28.08).',
    },
    total_harga: {
      type: Type.INTEGER,
      description:
        'Total harga pembayaran transaksi utama dalam angka bulat Rupiah dari baris Total Harga (contoh: 648527).',
    },
    operator: {
      type: Type.STRING,
      description: 'Nama operator SPBU jika tercetak (contoh: TRI MARJONO).',
    },
    instansi_pelanggan: {
      type: Type.STRING,
      description:
        'Nama instansi/pelanggan jika tercetak pada bagian customer card (contoh: UNIVERSITAS SEBELAS MARET - KANTOR PUS).',
    },
    plat_nomor: {
      type: Type.STRING,
      description:
        'Plat nomor kendaraan Indonesia pada struk (1-2 huruf depan, 1-4 angka, 1-3 huruf belakang, contoh: AD1150XA atau AD7741A). Abaikan angka ID setelah tanda garis miring seperti / 314131.',
    },
    confidence: {
      type: Type.STRING,
      description: 'tinggi, sedang, atau rendah berdasarkan keterbacaan struk.',
    },
    catatan: {
      type: Type.STRING,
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
  type: Type.OBJECT,
  properties: {
    nomor_ajuan: {
      type: Type.STRING,
      description:
        'Nomor ajuan atau nomor surat dinas resmi (contoh: 144724/P-169/2026 atau 412/UN27.11/TU/2026). Abaikan nomor halaman.',
    },
    unit_kerja: {
      type: Type.STRING,
      description: 'Nama unit kerja / fakultas / biro pengaju memo.',
    },
    tanggal_memo: {
      type: Type.STRING,
      description: 'Tanggal memo dalam format YYYY-MM-DD jika tertera.',
    },
    perihal: {
      type: Type.STRING,
      description: 'Ringkasan perihal memo dinas.',
    },
    nominal_anggaran: {
      type: Type.INTEGER,
      description: 'Nominal anggaran atau pencairan dana BBM jika tertera (0 jika tidak ada).',
    },
    confidence: {
      type: Type.STRING,
      description: 'tinggi, sedang, atau rendah.',
    },
    catatan: {
      type: Type.STRING,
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

async function callGeminiWithRetry<T>(fn: () => Promise<T>, maxRetries = 2): Promise<T> {
  let lastErr: unknown;
  for (let attempt = 0; attempt <= maxRetries; attempt++) {
    try {
      return await fn();
    } catch (err: unknown) {
      lastErr = err;
      const msg = String((err as { message?: string })?.message ?? err ?? '');
      const status = (err as { status?: number })?.status;
      const isTransient =
        err instanceof SyntaxError ||
        status === 429 ||
        status === 503 ||
        status === 500 ||
        /429|503|500|timeout|network|ECONNRESET|JSON/i.test(msg);
      if (!isTransient || attempt === maxRetries) {
        throw err;
      }
      await new Promise((r) => setTimeout(r, 700 * (attempt + 1)));
    }
  }
  throw lastErr;
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '15mb' }));

  app.get('/api/health', (_req, res) => {
    res.json({ ok: true, model: MODEL_NAME });
  });

  app.post('/api/scan', async (req, res) => {
    try {
      const { type = 'receipt', mimeType, data } = req.body ?? {};

      if (!mimeType || typeof mimeType !== 'string') {
        res.status(400).json({ ok: false, error: 'Parameter mimeType wajib diisi.' });
        return;
      }

      const normalizedMime = mimeType.toLowerCase().trim() === 'image/jpg' ? 'image/jpeg' : mimeType.toLowerCase().trim();
      if (!ALLOWED_MIME_TYPES.has(normalizedMime)) {
        res.status(400).json({
          ok: false,
          error: `Tipe file "${mimeType}" tidak didukung. Gunakan JPG, PNG, WEBP, atau PDF.`,
        });
        return;
      }

      if (!data || typeof data !== 'string') {
        res.status(400).json({ ok: false, error: 'Data base64 dokumen tidak ditemukan.' });
        return;
      }

      // Strip data URL prefix if caller sent it
      const base64Clean = data.includes(',') ? data.split(',')[1] : data;
      if (!base64Clean || base64Clean.length < 32) {
        res.status(400).json({ ok: false, error: 'File dokumen kosong atau rusak.' });
        return;
      }

      const ai = getGeminiClient();
      const isMemo = type === 'memo';

      const systemInstruction = isMemo
        ? 'Anda adalah asisten administrasi kendaraan dinas Universitas Sebelas Maret (UNS). Baca dokumen memo dinas / nota pencairan dengan presisi tinggi. Pastikan tidak tertukar antara nomor surat/ajuan dengan nomor halaman.'
        : 'Anda adalah sistem OCR & ekstraksi data struk SPBU Indonesia (Pertamina, Shell, BP, Vivo, AKR) untuk SPJ kendaraan dinas UNS. Baca setiap baris angka dan karakter dengan sangat teliti. Aturan penting: (1) Ambil Nama Produk, Harga/Liter, Volume, dan Total Harga HANYA dari blok transaksi utama — JANGAN pernah mengambil harga pembanding subsidi Biosolar/Pertalite di catatan kaki bagian bawah struk; (2) Untuk plat nomor kendaraan (contoh: AD1150XA, AD7741A, AD 1024 XA), ambil hanya kode plat nomor kendaraan dan abaikan ID pelanggan/odometer setelah garis miring seperti "/ 314131"; (3) Pastikan nomor SPBU (misal 4557132), lokasi SPBU (misal SPBU UNS, Jl. Ir. Sutami 36A), dan nomor transaksi terbaca utuh tanpa memotong digit; (4) Tanggal struk Indonesia menggunakan format DD/MM/YYYY.';

      const promptText = isMemo
        ? 'Ekstrak nomor ajuan/surat memo, unit kerja pengaju, tanggal memo (YYYY-MM-DD), perihal, dan nominal anggaran dari dokumen berikut.'
        : 'Ekstrak seluruh detail struk BBM SPBU pada gambar/dokumen ini: nomor SPBU, lokasi SPBU, waktu & tanggal (format Indonesia DD/MM/YYYY), nomor transaksi, shift, pompa, nama produk BBM, harga per liter, volume (liter), total harga, operator, instansi pelanggan, dan plat nomor kendaraan.';

      const parsed = await callGeminiWithRetry(async () => {
        const response = await ai.models.generateContent({
          model: MODEL_NAME,
          contents: {
            parts: [
              {
                inlineData: {
                  mimeType: normalizedMime,
                  data: base64Clean,
                },
              },
              { text: promptText },
            ],
          },
          config: {
            systemInstruction,
            temperature: 0,
            responseMimeType: 'application/json',
            responseSchema: isMemo ? MEMO_SCHEMA : RECEIPT_SCHEMA,
            thinkingConfig: {
              thinkingLevel: ThinkingLevel.LOW,
            },
          },
        });

        const rawText = (response.text ?? '').trim();
        return parseModelJson(rawText);
      });

      const result = isMemo ? parsed : normalizeReceiptResponse(parsed);

      res.json({
        ok: true,
        type: isMemo ? 'memo' : 'receipt',
        model: MODEL_NAME,
        result,
      });
    } catch (err: unknown) {
      console.error('Error on /api/scan:', err);
      const isJsonErr = err instanceof SyntaxError;
      const message = isJsonErr
        ? 'Format respons AI belum terbaca dengan sempurna. Silakan coba pindai ulang.'
        : (err as { message?: string })?.message ||
          'Terjadi kesalahan saat memindai dokumen dengan Gemini AI.';
      const status = (err as { status?: number })?.status;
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
