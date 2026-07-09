# ============================================================
#  Search Intent Analyzer — LOCAL VERSION
#  Adapted from Google Colab notebook for local python use.
#
#  HOW TO RUN:
#    1. Place your keywords.xlsx file in the same folder as this script.
#    2. Open a terminal in that folder.
#    3. Run:  python search_intent_analyzer.py
# ============================================================

# --------------- INSTALL (run once in your terminal) --------
#1. RUN ➝ python -m venv venv
#2. RUN ➝ source venv/bin/activate
#3. RUN ➝ pip install fake-useragent==1.5.1 rich scikit-learn openpyxl aiohttp beautifulsoup4 pandas numpy requests lxml
# ------------------------------------------------------------

import os, sys, math, time, json, logging, traceback, re, urllib.parse, asyncio, aiohttp
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from functools import lru_cache

import pandas as pd
import numpy as np
import requests
from bs4 import BeautifulSoup
from rich.console import Console
from rich.prompt import Prompt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from openpyxl import Workbook
from openpyxl.styles import PatternFill, Font
from fake_useragent import UserAgent

console = Console()

# ── Output folder (created next to this script) ─────────────
BASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Outcome")
os.makedirs(BASE_DIR, exist_ok=True)
console.print(f"[bold green]Output folder:[/bold green] {BASE_DIR}")


# ── 1. Locations, prompts, and input handling ────────────────

@dataclass
class LocationConfig:
    location_code: int
    language: str
    name: str

def initialize_locations() -> Dict[str, LocationConfig]:
    return {
        "AR": LocationConfig(2032, "es", "Argentina"),
        "BR": LocationConfig(2076, "pt", "Brazil"),
        "CA": LocationConfig(2124, "en", "Canada"),
        "CO": LocationConfig(2170, "es", "Colombia"),
        "CL": LocationConfig(2152, "es", "Chile"),
        "VE": LocationConfig(2862, "es", "Venezuela"),
        "PE": LocationConfig(2604, "es", "Peru"),
        "MX": LocationConfig(2484, "es", "Mexico"),
        "GB": LocationConfig(2826, "en", "United Kingdom"),
        "es-US": LocationConfig(2840, "es", "United States"),
        "US": LocationConfig(2840, "en", "United States"),
    }

def get_user_credentials() -> tuple:
    console.print("\n[bold]Please enter your DataForSEO credentials:[/bold]")
    email = Prompt.ask("Email")
    api_key = Prompt.ask("API Key", password=True)
    return email, api_key

def validate_credentials(email: str, api_key: str) -> bool:
    try:
        r = requests.get("https://api.dataforseo.com/v3/merchant/google/locations",
                         auth=(email, api_key), timeout=30)
        return r.status_code == 200
    except Exception:
        return False

def get_country_code() -> str:
    console.print("\n[bold]Available Countries:[/bold]")
    locations = initialize_locations()
    for code, loc in locations.items():
        console.print(f"  {code} - {loc.name}")
    while True:
        cc = Prompt.ask("\nEnter country code (e.g., US)").upper()
        if cc in locations:
            return cc
        console.print("[red]Invalid country code. Try again.[/red]")

def pick_uploaded_file(default_hint="keywords.xlsx") -> str:
    """
    LOCAL VERSION: lists files in the same folder as this script
    (instead of Colab's /content directory).
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))
    files = [f for f in os.listdir(script_dir)
             if os.path.isfile(os.path.join(script_dir, f))]
    console.print(f"\n[bold]Files in your project folder ({script_dir}):[/bold]")
    for f in files:
        console.print(f"  - {f}")
    fname = Prompt.ask(
        "\nEnter the Excel file name (must be in the same folder as this script)",
        default=default_hint
    )
    path = os.path.join(script_dir, fname)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"File not found: {path}\n"
            f"Make sure '{fname}' is in the same folder as search_intent_analyzer.py"
        )
    return path


# ── 2. DataForSEO client ─────────────────────────────────────

from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

@dataclass
class APIConfig:
    base_url: str = "https://api.dataforseo.com/v3"
    serp_endpoint_live: str = "/serp/google/organic/live/advanced"
    serp_task_post: str = "/serp/google/organic/task_post"
    serp_task_get: str = "/serp/google/organic/task_get/advanced"
    max_retries: int = 4
    retry_delay: int = 3
    timeout: int = 120

class DataForSEOClient:
    def __init__(self, email: str, api_key: str):
        self.email = email
        self.api_key = api_key
        self.config = APIConfig()

        self.session = requests.Session()
        self.session.auth = (email, api_key)
        self.session.headers.update({
            "User-Agent": UserAgent().random,
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Accept-Encoding": "gzip, deflate",
            "Connection": "keep-alive",
        })

        retry = Retry(
            total=self.config.max_retries,
            backoff_factor=1.2,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=frozenset(['GET','POST']),
            raise_on_status=False,
        )
        adapter = HTTPAdapter(max_retries=retry, pool_connections=20, pool_maxsize=20)
        self.session.mount("https://", adapter)
        self.session.mount("http://", adapter)

    def initialize_api_client(self) -> bool:
        try:
            r = self.session.get(f"{self.config.base_url}/merchant/google/locations",
                                 timeout=self.config.timeout)
            return r.status_code == 200
        except Exception:
            return False

    def _looks_truncated(self, r: requests.Response) -> bool:
        cl = r.headers.get("Content-Length")
        if cl and r.content is not None:
            try:
                if len(r.content) < int(cl):
                    return True
            except Exception:
                pass
        try:
            _ = r.json()
            return False
        except Exception:
            tail = r.text.strip()[-1:] if r.text else ""
            return tail not in ("}", "]")

    def _safe_json(self, r: requests.Response):
        try:
            return r.json()
        except Exception:
            txt = r.text
            if txt and not txt.rstrip().endswith(("}", "]")):
                raise ValueError("Response looks truncated / invalid JSON.")
            return json.loads(txt)

    def get_serp_results_live_strong(self, keyword: str, location_code: int, language: str) -> Optional[Dict]:
        url = f"{self.config.base_url}{self.config.serp_endpoint_live}"
        post_data = [{
            "keyword": keyword,
            "location_code": location_code,
            "language_code": language,
            "depth": 10,
            "se_domain": "google.com"
        }]
        for attempt in range(1, self.config.max_retries + 1):
            try:
                self.session.headers.update({"User-Agent": UserAgent().random})
                r = self.session.post(url, json=post_data, timeout=self.config.timeout)
                if r.status_code == 401:
                    raise RuntimeError("401 Unauthorized (check email/API key).")
                if r.status_code >= 400:
                    raise RuntimeError(f"HTTP {r.status_code}")
                if self._looks_truncated(r):
                    time.sleep(self.config.retry_delay * attempt)
                    continue
                data = self._safe_json(r)
                if not data or not data.get("tasks"):
                    time.sleep(self.config.retry_delay * attempt)
                    continue
                return data
            except Exception:
                if attempt >= self.config.max_retries:
                    return None
                time.sleep(self.config.retry_delay * attempt)
        return None

    def get_serp_results_reliable(self, keyword: str, location_code: int, language: str,
                                  poll_timeout_sec: int = 120, poll_interval_sec: float = 1.5) -> Optional[Dict]:
        base = self.config.base_url
        post_url = f"{base}{self.config.serp_task_post}"
        get_base = f"{base}{self.config.serp_task_get}"
        payload = [{
            "keyword": keyword,
            "location_code": location_code,
            "language_code": language,
            "depth": 10,
            "se_domain": "google.com",
        }]
        try:
            pr = self.session.post(post_url, json=payload, timeout=self.config.timeout)
            pr.raise_for_status()
            pdata = self._safe_json(pr)
            tasks = pdata.get("tasks") or []
            if not tasks or tasks[0].get("status_code") != 20000:
                return None
            task_id = tasks[0]["id"]
        except Exception:
            return None

        deadline = time.time() + poll_timeout_sec
        latest_payload = None
        while time.time() < deadline:
            try:
                gr = self.session.get(f"{get_base}/{task_id}", timeout=self.config.timeout)
                if self._looks_truncated(gr):
                    time.sleep(1.0)
                    continue
                gdata = self._safe_json(gr)
                latest_payload = gdata
                t = (gdata.get("tasks") or [None])[0]
                if not t or t.get("status_code") != 20000:
                    time.sleep(poll_interval_sec)
                    continue
                result = (t.get("result") or [None])[0]
                if not result:
                    time.sleep(poll_interval_sec)
                    continue
                items = result.get("items") or []
                if items:
                    return gdata
                time.sleep(poll_interval_sec)
            except Exception:
                time.sleep(poll_interval_sec)
        return latest_payload

    def get_serp_results(self, keyword: str, location_code: int, language: str,
                         mode: str = "reliable", debug: bool = False) -> Optional[dict]:
        if mode == "live":
            return self.get_serp_results_live_strong(keyword, location_code, language)
        data = self.get_serp_results_reliable(keyword, location_code, language)
        if data and data.get("tasks"):
            return data
        if debug:
            print(f"[get_serp_results] reliable returned no tasks for '{keyword}'. Falling back to LIVE...")
        data = self.get_serp_results_live_strong(keyword, location_code, language)
        if data and data.get("tasks"):
            return data
        if debug:
            print(f"[get_serp_results] LIVE also returned no tasks for '{keyword}'.")
        return None

    def close(self):
        self.session.close()


# ── 3. URL extraction + content heuristics ───────────────────

def extract_urls_from_response(api_response: Dict) -> List[str]:
    def collect_urls(obj, sink: set):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k == "url" and isinstance(v, str) and v.startswith(("http://", "https://")):
                    sink.add(v.strip())
                else:
                    collect_urls(v, sink)
        elif isinstance(obj, list):
            for it in obj:
                collect_urls(it, sink)
    urls_set: set = set()
    try:
        if not api_response:
            return []
        for t in (api_response.get("tasks") or []):
            collect_urls(t, urls_set)
        urls = [u for u in urls_set if isinstance(u, str) and u]
        return urls[:10]
    except Exception:
        return []

class ContentIndicators:
    BLOG_URL_INDICATORS = ['blog','blogs','article','articles','news','resources','topics','guides',
                           'insights','posts','tips','how-to','learn','ideas','thoughts','tutorials',
                           'explore','wiki','content','definitions','knowledge',
                           'articulo','articulos','noticia','noticias','recursos','temas','guias',
                           'consejos','como','aprende','publicaciones','tutoriales','ideas','contenido',
                           'conocimiento','entrada','entradas','publicacion','publicaciones']
    GLOSSARY_URL_INDICATORS = ['glossary','definition','definitions','dictionary','vocabulary','terms',
                               'glosario','definicion','definiciones','diccionario','vocabulario','terminos','terminologia']
    ECOMMERCE_URL_INDICATORS = ['shop','store','product','products','catalog','cart','checkout','offer','buy',
                                'sale','quote','quotes','pricing','estimate','brand','brands','model','models',
                                'filter','filters','sort-by','availability','collections','compare','specs','price','$',
                                'tienda','producto','productos','catalogo','carrito','comprar','oferta','venta','cotizar',
                                'cotizacion','cotizaciones','presupuesto','marca','marcas','modelo','modelos',
                                'filtro','filtros','ordenar','ordenar-por','disponibilidad','colecciones','comparar',
                                'precio','precios','costo','$']
    KNOWN_BLOG_PLATFORMS = ['medium.com','wordpress.com','blogger.com','tumblr.com','linkedin.com/pulse',
                            'dev.to','hashnode.com','ghost.io','substack.com','squarespace.com/blog',
                            'blogger.es','wordpress.es','webnode.es']

@lru_cache(maxsize=1000)
def analyze_url_structure(url: str) -> Optional[str]:
    try:
        try:
            decoded = urllib.parse.unquote(url)
            parsed = urllib.parse.urlparse(decoded)
        except:
            parsed = urllib.parse.urlparse(url)
        path_parts = parsed.path.lower().split('/')
        domain = parsed.netloc.lower()
        if parsed.path in ('', '/') and not parsed.query: return 'landing'
        if any(s in domain for s in ['play.google.com','apps.apple.com','itunes.apple.com']): return 'landing'
        if parsed.path.endswith('.pdf'): return 'pdf'
        if any(p in domain for p in ContentIndicators.KNOWN_BLOG_PLATFORMS): return 'blog'
        for part in path_parts:
            if any(x in part for x in ContentIndicators.BLOG_URL_INDICATORS): return 'blog'
            if any(x in part for x in ContentIndicators.GLOSSARY_URL_INDICATORS): return 'glossary'
            if any(x in part for x in ContentIndicators.ECOMMERCE_URL_INDICATORS): return 'ecommerce'
        return None
    except:
        return None

def fetch_page_content(url: str) -> Optional[str]:
    headers = {"User-Agent": UserAgent().random}
    try:
        r = requests.get(url, headers=headers, timeout=30, stream=True)
        if "application/pdf" in r.headers.get("Content-Type",""): return "pdf"
        if r.status_code == 200: return r.text
    except Exception:
        pass
    return None

class ContentScores:
    blog_high_weight=10; blog_low_weight=5
    landing_high_weight=10; landing_low_weight=5
    ecommerce_high_weight=10; ecommerce_low_weight=5

def analyze_page_content(html_content: str) -> Tuple[int,int,int]:
    if not html_content or html_content == "pdf": return 0,0,0
    soup = BeautifulSoup(html_content, "html.parser")
    blog=landing=ecom=0
    if soup.find(attrs={"type":"application/ld+json"}): blog += ContentScores.blog_high_weight
    if soup.find(['author','meta'], attrs={"name":"author"}): blog += ContentScores.blog_high_weight
    if soup.find(id=re.compile(r'comments|comentarios|disqus')): blog += ContentScores.blog_high_weight
    if len(soup.find_all(['h2','h3','h4']))>3: blog += ContentScores.blog_high_weight
    if soup.find(class_=re.compile(r'date|fecha|published|publicado|modified|modificado')): blog += ContentScores.blog_high_weight
    if soup.find(class_=re.compile(r'share|social|compartir|comparte')): blog += ContentScores.blog_low_weight
    if soup.find(class_=re.compile(r'sidebar|barra-lateral|lateral|menu-lateral')): blog += ContentScores.blog_low_weight
    if soup.find(class_=re.compile(r'category|categoria|tag|etiqueta')): blog += ContentScores.blog_low_weight
    if soup.find(class_=re.compile(r'related|similar|relacionado|relacionados')): blog += ContentScores.blog_low_weight
    if soup.find(class_=re.compile(r'hero|banner|jumbotron|portada|cabecera')): landing += ContentScores.landing_high_weight
    if soup.find(['form', 'input'], attrs={"type":"submit"}): landing += ContentScores.landing_high_weight
    if soup.find(class_=re.compile(r'cta|button|sign-up|boton|registrate|inscribete|unete')): landing += ContentScores.landing_high_weight
    if soup.find(class_=re.compile(r'pricing|plan|precio|precios|planes|tarifa|tarifas')): landing += ContentScores.landing_high_weight
    if soup.find(class_=re.compile(r'features|grid|caracteristicas|funciones|beneficios')): landing += ContentScores.landing_high_weight
    if soup.find(class_=re.compile(r'benefits|bullet|beneficios|ventajas|puntos')): landing += ContentScores.landing_low_weight
    if soup.find(class_=re.compile(r'stats|numbers|estadisticas|numeros|cifras')): landing += ContentScores.landing_low_weight
    if soup.find(class_=re.compile(r'value|proposition|valor|propuesta|propuesta-valor')): landing += ContentScores.landing_low_weight
    if soup.find(attrs={"itemtype": re.compile("schema.org/Product|schema.org/Offer")}): ecom += ContentScores.ecommerce_high_weight
    if soup.find(id=re.compile(r'add-to-cart|comprar|buy-button')): ecom += ContentScores.ecommerce_high_weight
    if soup.find(class_=re.compile(r'precio|price|cost|valor')): ecom += ContentScores.ecommerce_high_weight
    if soup.find(class_=re.compile(r'caracteristicas|specs|especificaciones')): ecom += ContentScores.ecommerce_high_weight
    if soup.find(class_=re.compile(r'quote|cotiza|cotizar|cotizacion|presupuesto|estimate')): ecom += ContentScores.ecommerce_high_weight
    if soup.find(class_=re.compile(r'modelo|model|brand|marca|availability|disponibilidad')): ecom += ContentScores.ecommerce_low_weight
    if soup.find(class_=re.compile(r'collections|colecciones|compare|comparar')): ecom += ContentScores.ecommerce_low_weight
    if soup.find(class_=re.compile(r'filters?|filtros?|ordenar|sort[-_]?by')): ecom += ContentScores.ecommerce_low_weight
    return blog, landing, ecom

def determine_page_type(url: str, html_content: str) -> Tuple[str,float]:
    url_type = analyze_url_structure(url)
    if url_type: return url_type, 1.0
    if html_content == "pdf": return "pdf", 1.0
    blog, landing, ecom = analyze_page_content(html_content)
    total = blog+landing+ecom
    if total == 0: return "unknown", 0.0
    scores = {"blog":blog, "landing":landing, "ecommerce":ecom}
    best = max(scores, key=scores.get)
    conf = scores[best]/total
    return best, conf


# ── 4. ML + Intent analyzer ──────────────────────────────────

class MLClassifier:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=1000, stop_words='english', ngram_range=(1,2))
        self.classifier = RandomForestClassifier(n_estimators=100, random_state=42)
        self.is_trained = False
        self.training_data, self.training_labels = [], []

    def extract_features(self, html_content: str) -> List[str]:
        if not html_content: return []
        if html_content == "pdf": return ["is_pdf"]
        soup = BeautifulSoup(html_content, "html.parser")
        feats = [f"tag_{t.name}" for t in soup.find_all()]
        feats += [f"class_{cls}" for t in soup.find_all(class_=True) for cls in t.get('class', [])]
        meta = soup.find_all('meta')
        feats += [f"meta_{m.get('name','unknown')}_{m.get('content','')[:50]}" for m in meta]
        if soup.find_all(attrs={"type":"application/ld+json"}): feats.append("has_schema_markup")
        text = soup.get_text(" ", strip=True).lower()
        if any(t in text for t in ['cotizar','cotizacion','presupuesto','quote','quotes','estimate','pricing']):
            feats.append("has_quote_cta")
        return feats

    def prepare_features(self, html_content: str) -> np.ndarray:
        feats = self.extract_features(html_content)
        if not feats: return np.zeros((1, self.vectorizer.max_features))
        return self.vectorizer.transform([' '.join(feats)]).toarray()

    def add_training_example(self, html_content: str, page_type: str):
        feats = self.extract_features(html_content)
        if feats:
            self.training_data.append(' '.join(feats))
            self.training_labels.append(page_type)

    def train_if_needed(self):
        if not self.is_trained and len(self.training_data) >= 10:
            X = self.vectorizer.fit_transform(self.training_data)
            self.classifier.fit(X, self.training_labels)
            self.is_trained = True

    def predict(self, html_content: str) -> Tuple[str,float]:
        if not self.is_trained: return "unknown", 0.0
        try:
            X = self.prepare_features(html_content)
            pred = self.classifier.predict(X)[0]
            conf = float(np.max(self.classifier.predict_proba(X)[0]))
            return pred, conf
        except Exception:
            return "unknown", 0.0

    def combine_predictions(self, rule_type: str, rule_conf: float, html_content: str) -> Tuple[str,float]:
        ml_type, ml_conf = self.predict(html_content)
        if rule_conf > 0.8: return rule_type, rule_conf
        if ml_conf > rule_conf: return ml_type, ml_conf
        return rule_type, max(rule_conf, ml_conf*0.8)

class SearchIntentAnalyzer:
    def __init__(self):
        self.ml_classifier = MLClassifier()

    def analyze_single_url(self, url: str) -> Tuple[str,float]:
        try:
            url_type = analyze_url_structure(url)
            if url_type: return url_type, 1.0
            content = fetch_page_content(url)
            if not content: return "unknown", 0.0
            rule_type, rule_conf = determine_page_type(url, content)
            if rule_conf > 0.8:
                self.ml_classifier.add_training_example(content, rule_type)
                self.ml_classifier.train_if_needed()
            return self.ml_classifier.combine_predictions(rule_type, rule_conf, content)
        except Exception:
            return "unknown", 0.0

    def analyze_keyword_intent(self, urls: List[str]) -> Tuple[str,float,Dict[str,int]]:
        if not urls: return "unknown", 0.0, {}
        results = [self.analyze_single_url(u) for u in urls]
        type_counts = {'blog':0,'landing':0,'glossary':0,'ecommerce':0,'pdf':0,'unknown':0}
        confs = {k:[] for k in type_counts}
        for t,c in results:
            type_counts[t]+=1; confs[t].append(c)
        total_valid = sum(type_counts.values()) - type_counts['unknown']
        if total_valid == 0: return "unknown", 0.0, type_counts
        for t in ['blog','landing','glossary','ecommerce','pdf']:
            if type_counts[t] >= 7:
                avg = (sum(confs[t])/len(confs[t])) if confs[t] else 0
                return t, avg, type_counts
        ssum = sum(sum(v) for v in confs.values() if v)
        ccnt = sum(len(v) for v in confs.values() if v)
        avg = (ssum/ccnt) if ccnt else 0
        return "mixed", avg, type_counts

    def calculate_confidence_score(self, conf: float) -> str:
        return "High" if conf>=0.8 else "Moderate" if conf>=0.6 else "Low"

    def generate_intent_distribution(self, counts: Dict[str,int]) -> str:
        parts = [f"{v}{k[0].upper()}" for k,v in counts.items() if v>0]
        return ", ".join(parts) if parts else "Unknown"


# ── 5. Results + Errors + Incremental Checkpoints ────────────

class ResultsManager:
    def __init__(self, output_dir: Path = Path(BASE_DIR)):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)

    def create_result_row(self, keyword: str, intent: str, confidence: str, distribution: str, urls) -> dict:
        safe_urls = [u.strip() for u in (urls or []) if isinstance(u, str) and u.strip()]
        return {
            "Keyword": keyword,
            "Search Intent": intent,
            "Confidence": confidence,
            "Distribution": distribution,
            "URLs": ", ".join(safe_urls),
        }

    def export_final_results(self, all_results: list) -> None:
        final_filename = self.output_dir / "final_analyzed_keywords.xlsx"
        df = pd.DataFrame(all_results)
        with pd.ExcelWriter(final_filename, engine="openpyxl") as writer:
            df.to_excel(writer, index=False)
            ws = writer.sheets["Sheet1"]
            for idx, col in enumerate(df.columns, 1):
                max_len = max(df[col].astype(str).apply(len).max(), len(col))
                ws.column_dimensions[chr(64+idx)].width = min(max_len+2, 100)
                ws.cell(1, idx).font = Font(bold=True)
            ccol = df.columns.get_loc("Confidence")+1
            for row in range(2, len(df)+2):
                cell = ws.cell(row, ccol)
                if cell.value == "High":
                    cell.fill = PatternFill(start_color="90EE90", end_color="90EE90", fill_type="solid")
                elif cell.value == "Low":
                    cell.fill = PatternFill(start_color="FFB6C1", end_color="FFB6C1", fill_type="solid")
        console.print(f"\n[bold green]Final results:[/bold green] {final_filename}")

    def save_incremental_csv(self, batch_rows: list, start_pct: int, end_pct: int,
                             base_name="keyword_run", add_timestamp=False):
        ts = datetime.now().strftime("%Y%m%d-%H%M%S") if add_timestamp else ""
        ts_part = f"_{ts}" if ts else ""
        fname = f"{base_name}_{start_pct}-{end_pct}{ts_part}.csv"
        fpath = self.output_dir / fname
        pd.DataFrame(batch_rows).to_csv(fpath, index=False)
        console.print(f"[cyan][{start_pct:02d}%→{end_pct:02d}%][/cyan] Saved {len(batch_rows)} rows -> {fpath}")

class ErrorHandler:
    def __init__(self):
        self.errors = []
        self.logger = self._setup_logger()

    def _setup_logger(self) -> logging.Logger:
        logger = logging.getLogger("search_intent_analyzer")
        logger.setLevel(logging.ERROR)
        log_dir = Path(os.path.dirname(os.path.abspath(__file__))) / "logs"
        log_dir.mkdir(exist_ok=True)
        log_file = log_dir / f"error_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        fh = logging.FileHandler(log_file)
        fh.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
        fh.setLevel(logging.ERROR)
        logger.addHandler(fh)
        console.print(f"Logger initialized: {log_file}")
        return logger

    def handle_api_error(self, keyword: str, error: Exception) -> None:
        msg = f"API Error for '{keyword}': {error}"
        self.logger.error(msg)
        self.errors.append({"type": "API Error", "keyword": keyword, "error": str(error), "ts": datetime.now()})
        console.print(f"[red]{msg}[/red]")

    def export_error_report(self) -> None:
        if not self.errors:
            return
        log_dir = Path(os.path.dirname(os.path.abspath(__file__))) / "logs"
        report = log_dir / f"error_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
        pd.DataFrame(self.errors).to_excel(report, index=False)
        console.print(f"Error report exported: {report}")

class ProgressCheckpoint:
    def __init__(self, total_count: int, thresholds=(0.2, 0.4, 0.6, 0.8, 1.0)):
        if total_count <= 0:
            raise ValueError("total_count must be > 0")
        self.total = total_count
        self.thresholds = list(thresholds)
        self.check_counts = [min(total_count, math.ceil(t*total_count)) for t in self.thresholds]
        for i in range(1, len(self.check_counts)):
            if self.check_counts[i] <= self.check_counts[i-1]:
                self.check_counts[i] = min(self.total, self.check_counts[i-1]+1)
        self.idx = 0
        self.last_saved_count = 0
        self.last_saved_pct = 0

    def step(self, processed_count: int, save_fn, results_list: List[Dict], **kwargs):
        while self.idx < len(self.check_counts) and processed_count >= self.check_counts[self.idx]:
            cutoff = self.check_counts[self.idx]
            batch = results_list[self.last_saved_count:cutoff]
            if batch:
                end_pct = int(round(self.thresholds[self.idx]*100))
                save_fn(batch_rows=batch, start_pct=self.last_saved_pct, end_pct=end_pct, **kwargs)
                self.last_saved_count = cutoff
                self.last_saved_pct = end_pct
            self.idx += 1


# ── 6. Excel loader + progress tracker ───────────────────────

def load_keywords_from_excel(file_path: str, keyword_col: str="keyword") -> pd.DataFrame:
    df = pd.read_excel(file_path)
    if keyword_col not in df.columns:
        raise ValueError(f"Excel must contain a '{keyword_col}' column.")
    return df

class ProgressTracker:
    def __init__(self, total_keywords: int):
        self.total_keywords = total_keywords
        self.processed_keywords = 0
        self.start_time = datetime.now()
        console.print(f"\nStarting analysis of {total_keywords} keywords @ {self.start_time:%Y-%m-%d %H:%M:%S}\n")

    def update(self, keyword: str):
        self.processed_keywords += 1
        pct = (self.processed_keywords/self.total_keywords)*100
        console.print(f"Analyzing: '{keyword}'  [{self.processed_keywords}/{self.total_keywords}]  ({pct:.1f}%)")


# ── 7. Main ───────────────────────────────────────────────────

def main():
    console.print("\n[bold magenta]Search Intent Analyzer — Local Version[/bold magenta]")
    console.print("="*40)

    # 1) Credentials
    email, api_key = get_user_credentials()
    if not validate_credentials(email, api_key):
        raise RuntimeError("Invalid DataForSEO credentials.")

    # 2) Market
    cc = get_country_code()
    loc = initialize_locations()[cc]

    # 3) Excel file (must be in the same folder as this script)
    console.print("\nYour Excel file must include a column named 'keyword'.")
    excel_path = pick_uploaded_file(default_hint="keywords.xlsx")

    # Init components
    api_client = DataForSEOClient(email, api_key)
    if not api_client.initialize_api_client():
        console.print("[yellow]Warning: API client init check did not return 200, continuing anyway...[/yellow]")

    error_handler = ErrorHandler()
    intent_analyzer = SearchIntentAnalyzer()
    results_manager = ResultsManager(Path(BASE_DIR))

    # Load keywords
    df = load_keywords_from_excel(excel_path, keyword_col="keyword")
    keywords = df["keyword"].astype(str).str.strip().tolist()
    if not keywords:
        raise RuntimeError("No keywords found in the Excel file.")
    total = len(keywords)
    tracker = ProgressTracker(total)

    # Checkpoint setup
    ckpt = ProgressCheckpoint(total_count=total, thresholds=(0.2,0.4,0.6,0.8,1.0))
    all_rows = []

    # Process
    for i, kw in enumerate(keywords, start=1):
        try:
            serp = api_client.get_serp_results(kw, loc.location_code, loc.language)
            if not serp:
                raise RuntimeError("No SERP results.")
            urls = extract_urls_from_response(serp)
            intent, conf, dist = intent_analyzer.analyze_keyword_intent(urls)
            conf_label = intent_analyzer.calculate_confidence_score(conf)
            dist_str = intent_analyzer.generate_intent_distribution(dist)
            row = results_manager.create_result_row(kw, intent, conf_label, dist_str, urls)
            all_rows.append(row)
            tracker.update(kw)

            ckpt.step(
                processed_count=i,
                save_fn=results_manager.save_incremental_csv,
                results_list=all_rows,
                base_name="keyword_run",
                add_timestamp=False,
            )

        except Exception as e:
            error_handler.handle_api_error(kw, e)
            continue

    # Final outputs
    results_manager.export_final_results(all_rows)
    error_handler.export_error_report()
    api_client.close()
    console.print(f"\n[bold green]Done! Results saved in: {BASE_DIR}[/bold green]")


if __name__ == "__main__":
    main()
