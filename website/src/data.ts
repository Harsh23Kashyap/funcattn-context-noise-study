// Loads public/data.json and the per-K case files, which build/project_data.py writes from validated results only.
export interface Claim { id: string; text: string; label: string; display_values: string[] }

export interface StudyData {
  schema: number;
  package_version: string;
  data_sha256: string;
  per_episode_sha256: string;
  claims: Claim[];
  methods: string[];
  sigmas: number[];
  K_grid: number[];
  cases: Record<string, { file: string; sha256: string }>;
  saved: {
    K: number; task: number; amplitude: number; phase: number; curve_label: string;
    x: number[]; y_clean: number[]; z: number[];
    mse_display: { FuncAttn: string[]; Intention: string[] };
  };
  chart: {
    mean_mse: { FuncAttn: number[]; Intention: number[] };
    mean_display: { FuncAttn: string[]; Intention: string[] };
    brackets: { sigma: number; claim: string; label: string }[];
  };
  cells: { K: number; sigma: number; ratio: number; ci95: number[]; category: string; display: string[] }[];
}

export interface CaseFile {
  schema: number;
  K: number;
  tasks: number;
  methods: string[];
  sigmas: number[];
  source: string;
  source_sha256: string;
  amplitude: number[];
  phase: number[];
  mse: Record<string, number[][]>;
}

async function getJson(name: string): Promise<unknown> {
  const res = await fetch(new URL(name, document.baseURI), { cache: "no-store" });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

export async function loadData(): Promise<StudyData> {
  const data = (await getJson("data.json")) as StudyData;
  if (data.schema !== 1 || !Array.isArray(data.claims) || !data.saved || !Array.isArray(data.cells)) throw new Error("unexpected data shape");
  return data;
}

export async function loadCases(file: string, K: number): Promise<CaseFile> {
  const cases = (await getJson(file)) as CaseFile;
  if (cases.schema !== 1 || cases.K !== K || !cases.mse || cases.amplitude.length !== cases.tasks) throw new Error("unexpected case file");
  return cases;
}
