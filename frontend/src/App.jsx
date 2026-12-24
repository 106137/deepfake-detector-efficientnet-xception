import { useCallback, useEffect, useRef, useState } from 'react';
import { motion } from 'framer-motion';
import {
  Activity, ArrowDown, ArrowRight, Binary, Check, ChevronDown,
  CircleHelp, Cpu, Fingerprint, ImagePlus, LoaderCircle, LockKeyhole,
  ScanFace, ScanLine, Shield, Sparkles, Waves, X,
} from 'lucide-react';

const API = import.meta.env.VITE_API_URL || 'http://localhost:8000';

function HeroOrb() {
  const orbRef = useRef(null);
  const trackPointer = (event) => {
    const bounds = event.currentTarget.getBoundingClientRect();
    const x = (event.clientX - bounds.left) / bounds.width - 0.5;
    const y = (event.clientY - bounds.top) / bounds.height - 0.5;
    if (orbRef.current) orbRef.current.style.transform = `rotateX(${-y * 14}deg) rotateY(${x * 18}deg)`;
  };
  const resetPointer = () => { if (orbRef.current) orbRef.current.style.transform = ''; };
  return <div className="orb-wrap" aria-hidden="true" onPointerMove={trackPointer} onPointerLeave={resetPointer}>
    <div className="orb-glow" />
    <div className="neural-orb" ref={orbRef}>
      <div className="orb-surface"><span className="mesh-line meridian-a" /><span className="mesh-line meridian-b" /><span className="mesh-line meridian-c" />
        <span className="mesh-line latitude-a" /><span className="mesh-line latitude-b" /><span className="mesh-line latitude-c" />
        <span className="orb-core" />
      </div>
      <span className="orbit-track orbit-one" /><span className="orbit-track orbit-two" />
      <i className="orb-node node-one" /><i className="orb-node node-two" /><i className="orb-node node-three" /><i className="orb-node node-four" />
    </div>
    <span className="orb-caption mono"><span className="live-dot" /> NEURAL FIELD // 01</span>
  </div>;
}

function SectionLabel({ children, number }) {
  return <div className="section-label mono"><span>{number}</span><i />{children}</div>;
}

function MetricCard({ icon: Icon, label, value, detail, tone = 'cyan' }) {
  return <div className={`metric-card tone-${tone}`}>
    <div className="metric-top"><span className="metric-icon"><Icon size={15} /></span><span className="metric-label mono">{label}</span></div>
    <div className="metric-value">{value}</div><div className="metric-detail">{detail}</div>
    <div className="metric-track"><span style={{ width: `${Math.min(100, Number(value) || 0)}%` }} /></div>
  </div>;
}

function App() {
  const [health, setHealth] = useState(null);
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState('');
  const [result, setResult] = useState(null);
  const [progress, setProgress] = useState(false);
  const [error, setError] = useState('');
  const [reveal, setReveal] = useState(50);
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef(null);
  const cardRef = useRef(null);

  useEffect(() => {
    fetch(`${API}/api/health`).then((r) => r.json()).then(setHealth)
      .catch(() => setHealth({ status: 'offline', device: '—', fine_tuned_weights_loaded: false, mode: 'offline' }));
  }, []);

  useEffect(() => () => { if (preview.startsWith('blob:')) URL.revokeObjectURL(preview); }, [preview]);

  const acceptFile = useCallback((next) => {
    if (!next) return;
    if (!['image/jpeg', 'image/png', 'image/webp'].includes(next.type)) {
      setError('Use a JPG, PNG, or WEBP image.'); return;
    }
    if (next.size > 10 * 1024 * 1024) { setError('Image exceeds the 10 MB limit.'); return; }
    setError(''); setResult(null); setFile(next); setPreview(URL.createObjectURL(next));
  }, []);

  const analyze = async () => {
    if (!file || progress) return;
    setProgress(true); setError(''); setResult(null);
    const form = new FormData(); form.append('file', file);
    try {
      const response = await fetch(`${API}/api/analyze`, { method: 'POST', body: form });
      const body = await response.json();
      if (!response.ok) throw new Error(body.detail || 'Analysis did not complete.');
      setResult(body);
    } catch (e) { setError(e.message || 'Could not reach the analysis server.'); }
    finally { setProgress(false); }
  };

  const tilt = (event) => {
    const box = cardRef.current?.getBoundingClientRect();
    if (!box || progress) return;
    const x = (event.clientX - box.left) / box.width - 0.5;
    const y = (event.clientY - box.top) / box.height - 0.5;
    cardRef.current.style.transform = `perspective(1100px) rotateX(${-y * 5}deg) rotateY(${x * 6}deg) translateY(-2px)`;
  };
  const resetTilt = () => { if (cardRef.current) cardRef.current.style.transform = ''; };

  const online = health?.status === 'ok';
  const fakeScore = result?.scores?.ensemble_fake_probability ?? 0;
  const gaugeColor = result?.verdict === 'FAKE' ? '#ff4c70' : '#00e6a8';

  return <div className="app-shell">
    <div className="noise" />
    <header className="topbar">
      <a className="brand" href="#top" aria-label="Cyber-Forensic home"><span className="brand-mark"><Fingerprint size={19} /></span><span>NOIR<span className="brand-dot">/</span>TRACE</span><span className="brand-divider" /><span className="brand-sub mono">FORENSIC SYSTEMS</span></a>
      <nav className="nav-links mono"><a href="#analyzer">ANALYZER</a><a href="#method">METHODOLOGY</a><a href="#about">ABOUT</a></nav>
      <div className={`api-status ${online ? 'is-online' : ''}`}><span className="status-dot" />{health ? (online ? 'SYSTEM ONLINE' : health.status === 'offline' ? 'API OFFLINE' : 'BOOTING') : 'CONNECTING'}</div>
    </header>

    <main id="top">
      <section className="hero section-wrap">
        <div className="hero-copy">
          <motion.div className="eyebrow mono" initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.6 }}><span className="eyebrow-line" /> IMAGE INTEGRITY / LAB 04</motion.div>
          <motion.h1 initial={{ opacity: 0, y: 22 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.08, duration: 0.72 }}>
            DeepFake &<br /><span className="gradient-title">Manipulated Image</span><br />Forensics<span className="title-period">.</span>
          </motion.h1>
          <p className="hero-description">A closer look at what the eye can’t catch.<br />Two vision systems. One explainable verdict.</p>
          <div className="hero-actions"><a className="button-primary" href="#analyzer">Open the lab <ArrowDown size={16} /></a><span className="scan-badge mono"><ScanLine size={14} /> FORENSIC SCAN ACTIVE</span></div>
          <div className="hero-footnote mono"><span>01</span> EVIDENCE FIRST. EXPLANATIONS ALWAYS.</div>
        </div>
        <HeroOrb />
        <div className="hero-side mono"><span>MODEL STACK</span><i />EFF-B4 / XCPN-299<i />GRAD-CAM / 1.3×</div>
      </section>

      <section className="lab-section section-wrap" id="analyzer">
        <SectionLabel number="01">THE ANALYZER</SectionLabel>
        <div className="lab-heading"><div><h2>Submit a frame.<br /><span>Interrogate the pixels.</span></h2></div><p className="mono">SINGLE IMAGE / FACE DETECTION REQUIRED<br />MAX PAYLOAD 10 MB · JPG / PNG / WEBP</p></div>
        <div className="lab-grid">
          <motion.div ref={cardRef} className={`upload-card glass-card ${dragging ? 'is-dragging' : ''} ${progress ? 'is-scanning' : ''}`} onMouseMove={tilt} onMouseLeave={resetTilt}
            onDragOver={(e) => { e.preventDefault(); setDragging(true); }} onDragLeave={() => setDragging(false)} onDrop={(e) => { e.preventDefault(); setDragging(false); acceptFile(e.dataTransfer.files?.[0]); }}>
            <div className="card-topline"><span className="mono"><span className="live-dot" /> INPUT CONSOLE</span><span className="mono dim">IMG / 01</span></div>
            <div className="upload-zone" onClick={() => inputRef.current?.click()} role="button" tabIndex={0} onKeyDown={(e) => e.key === 'Enter' && inputRef.current?.click()}>
              {preview ? <div className="preview-wrap"><img src={preview} alt="Selected forensic sample" /><div className="preview-tag mono"><Check size={12} /> IMAGE LOADED</div><button className="remove-file" aria-label="Remove image" onClick={(e) => { e.stopPropagation(); setFile(null); setPreview(''); setResult(null); }}><X size={15} /></button></div> : <>
                <div className="upload-orbit"><div className="upload-orbit-inner"><ImagePlus size={24} /></div><span /><span /></div>
                <h3>Drop your evidence here</h3><p>or browse local files</p><div className="format-chips mono"><span>JPG</span><span>PNG</span><span>WEBP</span><span>≤ 10MB</span></div>
              </>}
              <input ref={inputRef} type="file" accept="image/jpeg,image/png,image/webp" hidden onChange={(e) => acceptFile(e.target.files?.[0])} />
            </div>
            {progress && <div className="laser-scan"><span /><span className="mono">RUNNING DUAL-MODEL ANALYSIS</span></div>}
            <div className="card-footer"><div className="privacy-note"><LockKeyhole size={13} /><span>LOCAL ANALYSIS · IMAGE IS NOT STORED</span></div>
              <button className="button-primary analyze-button" onClick={analyze} disabled={!file || progress || !online}>{progress ? <><LoaderCircle className="spin" size={16} /> Scanning</> : <>Analyze image <ArrowRight size={16} /></>}</button></div>
            {error && <div className="inline-error" role="alert"><CircleHelp size={15} />{error}</div>}
          </motion.div>

          <div className="result-panel glass-card">
            <div className="card-topline"><span className="mono"><Activity size={14} /> ANALYSIS OUTPUT</span><span className="mono dim">{result ? `${result.processing_time_ms} MS` : 'AWAITING INPUT'}</span></div>
            {!result ? <div className="empty-result"><div className="empty-crosshair"><ScanFace size={30} /></div><span className="mono">NO EVIDENCE IN SESSION</span><p>Upload an image to generate an<br />explainable forensic readout.</p><div className="empty-rule"><i /><i /><i /><i /><i /></div></div> : <div className="result-content">
              <div className="verdict-row">
                <div className="confidence-ring" style={{ '--ring': gaugeColor, '--value': `${result.confidence * 3.6}deg` }}><div className="ring-center"><strong>{result.confidence.toFixed(0)}<small>%</small></strong><span className="mono">CONF.</span></div></div>
                <div className="verdict-copy"><span className="mono dim">ENSEMBLE VERDICT</span><h3 style={{ color: gaugeColor }}>{result.verdict}</h3><span className="mono verdict-caption"><span className="live-dot" style={{ background: gaugeColor }} />{result.verdict === 'FAKE' ? 'MANIPULATION SIGNAL' : 'AUTHENTICITY SIGNAL'}</span></div>
              </div>
              <div className="score-stack">
                <MetricCard icon={Cpu} label="EFFICIENTNET-B4 / P(FAKE)" value={result.scores.efficientnet_b4.toFixed(1)} detail="224 × 224 · visual artifact scan" />
                <MetricCard icon={Binary} label="XCEPTIONNET / P(FAKE)" value={result.scores.xception.toFixed(1)} detail="299 × 299 · texture analysis" tone="violet" />
              </div>
              <div className="ensemble-line"><span className="mono">FUSION · EFF-B4 50% + XCPN 50%</span><strong>{fakeScore.toFixed(1)}% <small>FAKE PROB.</small></strong></div>
              {result.processing_notice && <div className="demo-notice"><Sparkles size={14} /><span>{result.processing_notice}</span></div>}
            </div>}
          </div>
        </div>

        {result && <motion.div className="visual-evidence glass-card" initial={{ opacity: 0, y: 18 }} animate={{ opacity: 1, y: 0 }}>
          <div className="evidence-heading"><div><span className="mono section-kicker">EXPLAINABILITY / GRAD-CAM</span><h3>Where the model <span>looked.</span></h3></div><div className="evidence-legend mono"><span><i className="legend-cyan" /> ORIGINAL CROP</span><span><i className="legend-violet" /> ACTIVATION MAP</span></div></div>
          <div className="compare-frame">
            <img className="compare-base" src={`data:image/jpeg;base64,${result.cropped_face_base64}`} alt="MTCNN-aligned cropped face" />
            <div className="compare-overlay" style={{ clipPath: `inset(0 0 0 ${reveal}%)` }}><img src={`data:image/jpeg;base64,${result.gradcam_overlay_base64}`} alt="Grad-CAM heatmap overlay" /></div>
            <div className="compare-divider" style={{ left: `${reveal}%` }}><span><ArrowRight size={14} /></span></div>
            <label className="sr-only" htmlFor="compare-range">Compare original crop and Grad-CAM</label><input id="compare-range" className="compare-range" type="range" min="0" max="100" value={reveal} onChange={(e) => setReveal(Number(e.target.value))} />
            <span className="compare-label label-left mono">ALIGNED FACE</span><span className="compare-label label-right mono">GRAD-CAM</span>
          </div>
          <div className="align-status mono"><span className="align-check"><Check size={12} /></span> MTCNN ALIGNMENT VERIFIED <span className="align-sep">/</span> 1.3× CROP MARGIN <span className="align-sep">/</span> {result.device.toUpperCase()}</div>
        </motion.div>}
      </section>

      <section className="method-section section-wrap" id="method">
        <SectionLabel number="02">THE METHOD</SectionLabel>
        <div className="method-heading"><h2>From face to <span>evidence.</span></h2><p className="mono">FOUR STEPS · TWO MODELS · ONE EXPLANATION</p></div>
        <div className="pipeline-grid">
          {[
            { n: '01', icon: ScanFace, title: 'Face alignment', tag: 'MTCNN / 1.3×', text: 'Landmark-led detection aligns the eyes and preserves context around the facial boundary.' },
            { n: '02', icon: Cpu, title: 'EfficientNet-B4', tag: '224 × 224', text: 'A high-capacity visual feature extractor reads image-level manipulation signals.' },
            { n: '03', icon: Waves, title: 'XceptionNet', tag: '299 × 299', text: 'Depthwise separable convolutions inspect texture and blending inconsistencies.' },
            { n: '04', icon: ScanLine, title: 'Visual evidence', tag: 'GRAD-CAM', text: 'Equal-weight fusion combines both signals; Grad-CAM highlights influential regions.' },
          ].map(({ n, icon: Icon, title, tag, text }, i) => <motion.article className="pipeline-card" key={n} initial={{ opacity: 0, y: 14 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true }} transition={{ delay: i * 0.09 }}>
            <div className="pipeline-index mono"><span>{n}</span><i /></div><div className="pipeline-icon"><Icon size={19} /></div><h3>{title}</h3><span className="pipeline-tag mono">{tag}</span><p>{text}</p>{i < 3 && <ArrowRight className="pipeline-arrow" size={17} />}
          </motion.article>)}
        </div>
        <div className="research-note" id="about"><Shield size={16} /><p><strong>Research tool, not a verdict on truth.</strong> Results depend on model weights and image quality. In demo mode, predictions are illustrative and should not be used as evidence.</p><ChevronDown size={16} className="note-mark" /></div>
      </section>
    </main>

    <footer className="footer section-wrap"><a className="brand" href="#top"><span className="brand-mark"><Fingerprint size={17} /></span><span>NOIR<span className="brand-dot">/</span>TRACE</span></a><span className="mono footer-copy">CYBER-FORENSIC AI STUDIO <i /> BUILT FOR THE SIGNAL BENEATH</span><span className="mono footer-version">SYS. 1.04 <span>·</span> 2026</span></footer>
  </div>;
}

export default App;
