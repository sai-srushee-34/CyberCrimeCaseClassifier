// Serverless replacement for the Flask /api/predict endpoint.
// The trained scikit-learn model (models/best_model.joblib) is not committed to
// the repository and Python/Flask cannot run on Netlify, so this endpoint uses a
// weighted keyword lexicon over the same 8 categories and returns the same JSON
// shape the frontend expects.

type Lexicon = Record<string, number>;

const CATEGORIES: Record<string, { icon: string; explanation: string; terms: Lexicon }> = {
  Phishing: {
    icon: "mark_email_unread",
    explanation:
      "The complaint exhibits strong indicators of deceptive communication, credential harvesting portals, spoofed links, and artificial account urgency.",
    terms: {
      phishing: 4, link: 2, clicked: 2, "clicked link": 3, email: 1.5, sms: 1.5, "fake website": 3,
      spoofed: 3, verify: 1.5, "verify account": 3, "kyc update": 3, kyc: 2, login: 1, credentials: 2,
      password: 1, suspended: 2, "account suspended": 3, urgent: 1.5, bill: 1, electricity: 2,
      "electricity bill": 3, message: 1, lottery: 2, prize: 2, won: 1, reward: 1.5, "bank details": 2,
    },
  },
  "Online Financial Fraud": {
    icon: "payments",
    explanation:
      "The narrative features prominent indicators of unauthorized fund transfers, deceptive payment requests, fraudulent UPI/card transactions, and OTP manipulation.",
    terms: {
      upi: 3, otp: 3, debited: 3, transaction: 2, transferred: 2, "money transferred": 3, bank: 1.5,
      "credit card": 2.5, "debit card": 2.5, card: 1, payment: 1.5, rs: 1, "₹": 1.5, rupees: 1.5,
      loan: 1.5, investment: 2.5, trading: 2, crypto: 2, refund: 1.5, wallet: 1.5, paytm: 2,
      "google pay": 2, phonepe: 2, unauthorized: 1.5, "without consent": 2, fraud: 1.5, scam: 1,
      "customer care": 2, "remote access": 2, anydesk: 3, "lost money": 2.5, account: 0.5,
    },
  },
  "Identity Theft": {
    icon: "badge",
    explanation:
      "Strong correlation detected with misuse of identity documents, unauthorized document submissions, fraudulent loans in the victim's name, and personal impersonation.",
    terms: {
      aadhaar: 3, aadhar: 3, pan: 2.5, "pan card": 3, identity: 2.5, "identity theft": 4, "my name": 2,
      "in my name": 3, documents: 2, document: 1.5, "sim card": 2, sim: 1.5, passport: 2.5,
      forged: 2.5, impersonat: 2, "loan in my name": 4, "credit report": 2.5, "personal details": 2,
      "personal information": 2, stolen: 1, misused: 2,
    },
  },
  "Account Hacking": {
    icon: "lock_reset",
    explanation:
      "High lexical affinity with unauthorized account takeover, compromised login credentials, bypassed security verification, and lockouts.",
    terms: {
      hacked: 4, hack: 3, hacker: 3, "account hacked": 4, compromised: 3, "locked out": 3,
      "password changed": 3.5, "changed password": 3, "cannot login": 3, "unable to login": 3,
      "can't login": 3, login: 1, "two-factor": 2, "2fa": 2, recovery: 2, "recovery email": 3,
      takeover: 3, "unauthorized access": 3, access: 1, instagram: 1, whatsapp: 1, facebook: 1,
      gmail: 1.5, email: 0.5,
    },
  },
  "Cyberbullying / Online Harassment": {
    icon: "record_voice_over",
    explanation:
      "Strong pattern resonance for persistent intimidation, abusive language, unwanted contact, threatening messages, and online defamation.",
    terms: {
      harass: 3, harassment: 4, harassing: 3.5, bully: 3, bullying: 4, threat: 2.5, threatening: 3,
      threatened: 3, abusive: 3, abuse: 2.5, stalking: 3.5, stalk: 3, morphed: 3.5, obscene: 3,
      vulgar: 3, defam: 3, blackmail: 3, sextortion: 4, troll: 2.5, insult: 2, comments: 1.5,
      messages: 1, "keeps messaging": 3, intimidat: 3, "private photos": 3, leak: 2,
    },
  },
  "Fake Social Media Account": {
    icon: "face",
    explanation:
      "Significant indicator density for profile cloning, stolen photographs, duplicate profile creation, and impersonation of a person's identity.",
    terms: {
      "fake profile": 4, "fake account": 4, fake: 1.5, profile: 2, impersonat: 2.5, "my photos": 3,
      "my photo": 3, "using my": 2, duplicate: 2.5, cloned: 3, clone: 2.5, instagram: 1.5,
      facebook: 1.5, twitter: 1, "social media": 2, "friend requests": 3, followers: 1.5,
      "pretending to be": 3.5, "posing as": 3,
    },
  },
  "Malware / Ransomware": {
    icon: "terminal",
    explanation:
      "Pronounced technical indicators for malicious executables, unauthorized data encryption, device lockouts, and ransom or extortion demands.",
    terms: {
      malware: 4, ransomware: 4, virus: 3, trojan: 3.5, encrypted: 3, encrypt: 3, ransom: 3.5,
      bitcoin: 1.5, files: 1.5, computer: 1.5, laptop: 1.5, apk: 3, downloaded: 2, download: 1.5,
      app: 1, installed: 2, spyware: 3.5, keylogger: 3.5, "pop-up": 2, popup: 2, slow: 1,
      locked: 1.5, attachment: 2, "screen locked": 3, extension: 1.5,
    },
  },
  "Online Shopping Fraud": {
    icon: "shopping_bag",
    explanation:
      "Strong characteristics of deceptive e-commerce platforms, undelivered orders, bogus courier tracking, and seller non-responsiveness after payment.",
    terms: {
      ordered: 3, order: 2.5, delivery: 2.5, delivered: 2.5, "not delivered": 3.5, "never received": 3,
      product: 2.5, seller: 3, shopping: 3, "e-commerce": 3, website: 1, courier: 2.5, parcel: 2.5,
      amazon: 2, flipkart: 2, meesho: 2, "cash on delivery": 3, item: 2, purchase: 2.5, bought: 2.5,
      "wrong product": 3, "online store": 3, "no response": 1.5, refund: 1.5, olx: 3,
    },
  },
};

const CATEGORY_NAMES = Object.keys(CATEGORIES);

function normalize(text: string): string {
  return " " + text.toLowerCase().replace(/[^a-z0-9₹\-' ]+/g, " ").replace(/\s+/g, " ").trim() + " ";
}

function countMatches(haystack: string, term: string): number {
  // Terms ending without a full word (e.g. "impersonat") match as prefixes.
  const prefix = !/\s/.test(term) && ["impersonat", "harass", "defam", "intimidat"].includes(term);
  const escaped = term.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const pattern = term === "₹" ? "₹" : prefix ? `\\b${escaped}\\w*` : `(?<![a-z0-9])${escaped}(?![a-z0-9])`;
  return (haystack.match(new RegExp(pattern, "g")) || []).length;
}

function classify(raw: string) {
  const text = normalize(raw);
  const scores: number[] = [];
  const hits: Record<string, number> = {};

  for (const name of CATEGORY_NAMES) {
    let score = 0;
    for (const [term, weight] of Object.entries(CATEGORIES[name].terms)) {
      const n = countMatches(text, term);
      if (n > 0) {
        const contribution = weight * (1 + Math.log(n));
        score += contribution;
        hits[term] = Math.max(hits[term] ?? 0, contribution);
      }
    }
    scores.push(score);
  }

  // Softmax over scores (temperature tuned so a clear winner gets high confidence).
  const temperature = 1.6;
  const max = Math.max(...scores);
  const exps = scores.map((s) => Math.exp((s - max) / temperature));
  const sum = exps.reduce((a, b) => a + b, 0);
  const probs = exps.map((e) => e / sum);

  const ranked = probs.map((p, i) => ({ name: CATEGORY_NAMES[i], p })).sort((a, b) => b.p - a.p);
  const maxHit = Math.max(1, ...Object.values(hits));
  const tokens = Object.entries(hits)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 4)
    .map(([word, v]) => ({ word, score: (v / maxHit).toFixed(2) }));

  return { ranked, tokens, matched: max > 0 };
}

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });

export default async (req: Request) => {
  if (req.method !== "POST") return json({ error: "Method not allowed. Use POST." }, 405);

  let data: { text?: unknown } = {};
  try {
    data = await req.json();
  } catch {
    data = {};
  }
  const rawText = String(data?.text ?? "").trim();
  if (!rawText) return json({ error: "Complaint narrative text is required." }, 400);

  const start = performance.now();
  const { ranked, tokens, matched } = classify(rawText);
  const elapsed = Math.max(1, Math.round(performance.now() - start));
  const top = ranked[0];
  const info = CATEGORIES[top.name];

  return json({
    category: top.name,
    icon: info.icon,
    confidence: `${(top.p * 100).toFixed(1)}%`,
    confidenceNum: Math.round(top.p * 1000) / 10,
    model: "Keyword lexicon classifier (web demo)",
    latency: `${elapsed}ms`,
    explanation: matched
      ? info.explanation
      : "No strong cybercrime indicators were found in this description. Try adding more detail about what happened.",
    tokens,
    distribution: ranked.slice(0, 3).map((r) => ({
      name: r.name,
      score: `${(r.p * 100).toFixed(1)}%`,
      width: `${(r.p * 100).toFixed(1)}%`,
      color: "bg-primary",
    })),
  });
};

export const config = { path: "/api/predict" };
