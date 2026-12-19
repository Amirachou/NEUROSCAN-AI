import { Suspense, useEffect, useMemo, useRef, useState } from 'react'
import { Canvas, useFrame } from '@react-three/fiber'
import { Float, Line, OrbitControls, Sparkles } from '@react-three/drei'
import { motion, AnimatePresence } from 'framer-motion'
import { Activity, ArrowDown, ArrowUpRight, Brain, Check, ChevronRight, CircleHelp, Cpu, FileImage, Fingerprint, FlaskConical, Layers3, Menu, Microscope, ScanLine, ShieldCheck, Sparkles as SparkleIcon, UploadCloud, X } from 'lucide-react'
import * as THREE from 'three'

const API = (import.meta.env.VITE_API_URL || '').replace(/\/$/, '')

function BrainModel() {
  const group = useRef<THREE.Group>(null)
  const points = useMemo(() => {
    const arr: [number, number, number][] = []
    for (let i = 0; i < 34; i++) {
      const y = (Math.random() - .5) * 2.15
      const a = Math.random() * Math.PI * 2
      const r = .88 + Math.random() * .18
      arr.push([Math.cos(a) * r * .86, y, Math.sin(a) * r * .72])
    }
    return arr
  }, [])
  useFrame((state, delta) => { if (group.current) { group.current.rotation.y += delta * .10; group.current.rotation.z = Math.sin(state.clock.elapsedTime * .22) * .035 } })
  return <group ref={group} rotation={[.08, -.35, .04]}>
    <Float speed={1.1} rotationIntensity={.07} floatIntensity={.12}>
      <mesh scale={[.82, 1.12, .72]}><icosahedronGeometry args={[1, 5]} /><meshPhysicalMaterial color="#a5d5d1" roughness={.34} metalness={.12} transmission={.08} transparent opacity={.88} wireframe /></mesh>
      <mesh position={[-.39, .02, .02]} scale={[.53, .91, .57]}><sphereGeometry args={[1, 40, 40]} /><meshPhysicalMaterial color="#6db9b3" roughness={.52} metalness={.12} transparent opacity={.58} /></mesh>
      <mesh position={[.39, .02, .02]} scale={[.53, .91, .57]}><sphereGeometry args={[1, 40, 40]} /><meshPhysicalMaterial color="#6db9b3" roughness={.52} metalness={.12} transparent opacity={.58} /></mesh>
      {points.map((p, i) => <mesh key={i} position={p}><sphereGeometry args={[.018 + (i % 3) * .006, 10, 10]} /><meshBasicMaterial color={i % 4 === 0 ? '#e8bd8a' : '#b5eeea'} /></mesh>)}
      <mesh position={[0, -.84, -.02]} scale={[.42, .3, .42]}><sphereGeometry args={[1, 32, 24]} /><meshStandardMaterial color="#6aa8a4" roughness={.65} /></mesh>
    </Float>
    <Sparkles count={80} scale={[3.4, 3.2, 2.8]} size={1.7} speed={.2} color="#9ce4dc" opacity={.5} />
  </group>
}

function BrainScene() {
  return <Canvas camera={{ position: [0, 0, 4.5], fov: 38 }} dpr={[1, 1.5]} gl={{ alpha: true, antialias: true }}>
    <ambientLight intensity={1.6} /><directionalLight position={[3, 4, 5]} intensity={2.3} color="#d5fff9" /><pointLight position={[-3, -2, 2]} intensity={2.2} color="#c68e68" />
    <Suspense fallback={null}><BrainModel /></Suspense>
    <OrbitControls enableZoom={false} enablePan={false} autoRotate autoRotateSpeed={.35} minPolarAngle={Math.PI / 2.5} maxPolarAngle={Math.PI / 1.7} />
  </Canvas>
}

type Prediction = { predicted_class: string | null; scores: Record<string, number>; notice?: string; gradcam?: string | null; segmentation_mask?: string | null; segmentation_overlay?: string | null; available?: { classification: boolean; gradcam: boolean; segmentation: boolean } }
const pretty = (s: string) => s.replaceAll('_', ' ').replace(/\b\w/g, c => c.toUpperCase())

function App() {
  const [apiState, setApiState] = useState<'checking'|'online'|'offline'>('checking')
  const [file, setFile] = useState<File | null>(null)
  const [preview, setPreview] = useState('')
  const [result, setResult] = useState<Prediction | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [mobileOpen, setMobileOpen] = useState(false)
  const [dragActive, setDragActive] = useState(false)
  const [threshold, setThreshold] = useState(50)
  const [opacity, setOpacity] = useState(45)
  const [visualMode, setVisualMode] = useState<'gradcam'|'mask'|'overlay'>('gradcam')
  const inputRef = useRef<HTMLInputElement>(null)

  useEffect(() => {
    let alive = true
    if (!API) { setApiState('offline'); return }
    fetch(API + '/health').then(r => r.ok ? r.json() : Promise.reject()).then(d => { if (alive) setApiState(d.classifier_loaded || d.segmentation_loaded || d.model_loaded ? 'online' : 'offline') }).catch(() => { if (alive) setApiState('offline') })
    return () => { alive = false }
  }, [])

  useEffect(() => { if (!file) { setPreview(''); return }; const u = URL.createObjectURL(file); setPreview(u); return () => URL.revokeObjectURL(u) }, [file])
  const choose = (f?: File) => {
    setError(''); setResult(null)
    if (!f) return
    if (!['image/png','image/jpeg','image/webp'].includes(f.type)) { setError('Please choose a PNG, JPEG or WebP image.'); return }
    if (f.size > 10 * 1024 * 1024) { setError('Image must be smaller than 10 MB.'); return }
    setFile(f)
  }
  async function analyse() {
    if (!file || !API) { setError('The inference API is not connected yet. Configure VITE_API_URL to enable live analysis.'); return }
    setBusy(true); setError(''); setResult(null)
    try {
      const body = new FormData(); body.append('file', file)
      const response = await fetch(API + '/predict?threshold=' + (threshold / 100) + '&opacity=' + (opacity / 100), { method: 'POST', body })
      const data = await response.json()
      if (!response.ok) throw new Error(data.detail || 'Analysis request failed.')
      setResult(data); setVisualMode(data.gradcam ? 'gradcam' : data.segmentation_mask ? 'mask' : 'overlay')
    } catch (e) { setError(e instanceof Error ? e.message : 'Unable to reach the inference service.') }
    finally { setBusy(false) }
  }
  const sorted = result ? Object.entries(result.scores).sort((a,b) => b[1]-a[1]) : []

  return <div className="site-shell">
    <div className="ambient ambient-one" /><div className="ambient ambient-two" />
    <header className="topbar">
      <a className="brand" href="#top"><span className="brand-mark"><Brain size={20}/></span><span>NEUROSCAN<span className="brand-ai"> AI</span><small>AI IMAGING PLATFORM</small></span></a>
      <nav className={mobileOpen ? 'nav-links nav-open' : 'nav-links'}><a href="#platform" onClick={()=>setMobileOpen(false)}>Platform</a><a href="#technology" onClick={()=>setMobileOpen(false)}>Technology</a><a href="#research" onClick={()=>setMobileOpen(false)}>Research</a><a className="nav-cta" href="#workspace" onClick={()=>setMobileOpen(false)}>Explore workspace <ArrowUpRight size={15}/></a></nav>
      <button className="menu-toggle" onClick={()=>setMobileOpen(!mobileOpen)} aria-label="Toggle menu">{mobileOpen?<X/>:<Menu/>}</button>
    </header>

    <main id="top">
      <section className="hero">
        <div className="hero-copy">
          <motion.div className="eyebrow" initial={{opacity:0,y:12}} animate={{opacity:1,y:0}} transition={{duration:.7}}><span className="eyebrow-dot"/> INTELLIGENCE, IN A NEW DIMENSION <span className="eyebrow-line"/></motion.div>
          <motion.h1 initial={{opacity:0,y:24}} animate={{opacity:1,y:0}} transition={{duration:.8,delay:.12}}>See beyond<br/>the <em>scan.</em></motion.h1>
          <motion.p className="hero-lede" initial={{opacity:0,y:18}} animate={{opacity:1,y:0}} transition={{duration:.8,delay:.25}}>Exploring brain MRI through the lens of artificial intelligence. A research environment for image classification, segmentation and visual explainability.</motion.p>
          <motion.div className="hero-actions" initial={{opacity:0}} animate={{opacity:1}} transition={{delay:.55}}><a className="button-primary" href="#workspace">Enter the workspace <ArrowUpRight size={17}/></a><a className="text-link" href="#technology">Discover the science <ArrowDown size={15}/></a></motion.div>
          <div className="hero-foot"><span><span className={'status-dot '+(apiState==='online'?'is-live':'')}/>{apiState==='checking'?'Checking inference service':apiState==='online'?'Inference service connected':'Inference service unavailable'}</span><span className="mono">BRISC 2025 · RESNET18 / U-NET</span></div>
        </div>
        <motion.div className="hero-art" initial={{opacity:0,scale:.94}} animate={{opacity:1,scale:1}} transition={{duration:1.2,delay:.1}}>
          <div className="art-orbit orbit-a"/><div className="art-orbit orbit-b"/><div className="art-cross cross-a"/><div className="art-cross cross-b"/>
          <div className="brain-canvas"><BrainScene/></div>
          <div className="art-label label-top"><span>NEURAL FORM / 001</span><i/></div><div className="art-label label-bottom"><span>STRUCTURE · SIGNAL · INSIGHT</span><b>3D</b></div>
          <div className="scan-tag"><ScanLine size={15}/> MRI INTELLIGENCE</div>
          <div className="coordinate coord-one">42° 18' N<br/>18° 06' E</div><div className="coordinate coord-two">FIG. 01 — CORTICAL STUDY</div>
        </motion.div>
        <div className="hero-index">01 <span/> 04</div>
      </section>

      <section className="ticker"><div className="ticker-track"><span>COMPUTER VISION</span><b>✳</b><span>NEURAL NETWORKS</span><b>✳</b><span>MEDICAL IMAGING</span><b>✳</b><span>EXPLAINABLE AI</span><b>✳</b><span>COMPUTER VISION</span><b>✳</b><span>NEURAL NETWORKS</span><b>✳</b><span>MEDICAL IMAGING</span><b>✳</b><span>EXPLAINABLE AI</span><b>✳</b></div></section>

      <section className="intro section-wrap" id="platform"><div className="section-kicker">01 / THE PLATFORM</div><div className="intro-grid"><h2>Where imaging<br/>meets <em>intelligence.</em></h2><div className="intro-text"><p>NEUROSCAN AI brings together deep learning models and an intuitive visual workspace to explore patterns in brain MRI data.</p><p className="muted">Built around the BRISC 2025 dataset, combining trained vision models with an interactive workspace for transparent image exploration and model evaluation.</p></div></div>
        <div className="feature-grid"><article className="feature-card"><div className="feature-icon"><Layers3/></div><span className="feature-no">01</span><h3>Image classification</h3><p>Explore four dataset categories with a ResNet18-based image classifier.</p><div className="feature-foot">RESNET18 <ArrowUpRight size={15}/></div></article><article className="feature-card"><div className="feature-icon"><ScanLine/></div><span className="feature-no">02</span><h3>Region segmentation</h3><p>Inspect model-generated foreground masks with a U-Net architecture.</p><div className="feature-foot">U-NET <ArrowUpRight size={15}/></div></article><article className="feature-card"><div className="feature-icon"><SparkleIcon/></div><span className="feature-no">03</span><h3>Visual explainability</h3><p>Use Grad-CAM to explore image regions associated with model outputs.</p><div className="feature-foot">GRAD-CAM <ArrowUpRight size={15}/></div></article></div>
      </section>

      <section className="workspace-section" id="workspace"><div className="section-wrap"><div className="workspace-heading"><div><div className="section-kicker">02 / INTERACTIVE WORKSPACE</div><h2>Bring an image.<br/><em>Explore its patterns.</em></h2></div><div className="workspace-note"><span className="live-indicator"/><span>MODEL WORKSPACE</span><p>Upload a supported MRI image to request a classification from the connected model API.</p></div></div>
        <div className="workbench"><div className="workbench-top"><div className="workbench-title"><span className="mini-brain"><Brain size={17}/></span><div><b>Image analysis</b><small>NEUROSCAN / SESSION 001</small></div></div><div className="workbench-status"><span className={'status-dot '+(apiState==='online'?'is-live':'')}/>{apiState==='online'?'MODEL CONNECTED':'API NOT CONNECTED'}</div></div>
          <div className="workbench-body"><div className="upload-panel"><div className="panel-label"><span>01 — SOURCE IMAGE</span><span>PNG / JPG / WEBP</span></div>
            <input ref={inputRef} type="file" accept="image/png,image/jpeg,image/webp" hidden onChange={e=>choose(e.target.files?.[0])}/>
            {preview ? <div className="image-preview"><img src={preview} alt="MRI upload preview"/><button className="remove-image" onClick={()=>{setFile(null);setResult(null);if(inputRef.current)inputRef.current.value=''}} aria-label="Remove image"><X size={16}/></button><div className="preview-caption"><FileImage size={14}/>{file?.name}</div></div> : <button className={dragActive ? "dropzone is-dragging" : "dropzone"} onClick={()=>inputRef.current?.click()} onDragOver={e=>{e.preventDefault();setDragActive(true)}} onDragLeave={()=>setDragActive(false)} onDrop={e=>{e.preventDefault();setDragActive(false);choose(e.dataTransfer.files?.[0])}}><span className="upload-symbol"><UploadCloud size={25}/></span><b>{dragActive ? "Release to add your MRI image" : "Drop your MRI image here"}</b><span>or click to browse your files</span><small>Maximum file size · 10 MB</small></button>}
            <div className="upload-actions"><button className="button-primary analyse-button" disabled={!file||busy} onClick={analyse}>{busy?'Analysing image…':'Run classification'} <ChevronRight size={17}/></button><span className="secure-note"><ShieldCheck size={14}/> Processed via configured API</span></div>
            {error && <div className="error-note"><CircleHelp size={15}/>{error}</div>}
          </div>
          <div className="results-panel"><div className="panel-label"><span>02 — MODEL OUTPUT</span><span>CLASSIFICATION</span></div>
            <AnimatePresence mode="wait">{result ? <motion.div key="result" initial={{opacity:0,y:12}} animate={{opacity:1,y:0}} exit={{opacity:0}} className="result-content"><div className="result-kicker"><Check size={14}/> INFERENCE COMPLETE</div><div className="result-class">{result.predicted_class ? pretty(result.predicted_class) : 'Models unavailable'}</div><p className="result-disclaimer">Top predicted dataset category</p><div className="score-list">{sorted.map(([name,value])=><div className="score-row" key={name}><div><span>{pretty(name)}</span><b>{(value*100).toFixed(1)}%</b></div><div className="score-track"><motion.div initial={{width:0}} animate={{width:(value*100)+'%'}} transition={{duration:.8}}/></div></div>)}</div><div className="notice-inline">{result.notice || 'Research output only. Not a diagnosis.'}</div>
              {(result.gradcam || result.segmentation_mask || result.segmentation_overlay) && <div className="visual-output">
                <div className="visual-output-head"><span>MODEL VISUALISATIONS</span><span>EXPLORATORY</span></div>
                <div className="visual-tabs">
                  {result.gradcam && <button className={visualMode==='gradcam'?'active':''} onClick={()=>setVisualMode('gradcam')}>Grad-CAM</button>}
                  {result.segmentation_mask && <button className={visualMode==='mask'?'active':''} onClick={()=>setVisualMode('mask')}>Mask</button>}
                  {result.segmentation_overlay && <button className={visualMode==='overlay'?'active':''} onClick={()=>setVisualMode('overlay')}>Overlay</button>}
                </div>
                <div className="visual-image">{(visualMode==='gradcam'?result.gradcam:visualMode==='mask'?result.segmentation_mask:result.segmentation_overlay) && <img src={(visualMode==='gradcam'?result.gradcam:visualMode==='mask'?result.segmentation_mask:result.segmentation_overlay) || ''} alt={visualMode==='gradcam'?'Grad-CAM explanatory heatmap':visualMode==='mask'?'Predicted segmentation mask':'Segmentation overlay'} />}</div>
                {result.segmentation_overlay && <div className="visual-controls"><label>Threshold <b>{threshold}%</b><input type="range" min="10" max="90" step="5" value={threshold} onChange={e=>setThreshold(Number(e.target.value))}/></label><label>Mask opacity <b>{opacity}%</b><input type="range" min="10" max="90" step="5" value={opacity} onChange={e=>setOpacity(Number(e.target.value))}/></label><button onClick={analyse} disabled={busy}>Update mask</button></div>}
              </div>}
              {result.available && <div className="availability-row"><span>Grad-CAM {result.available.gradcam?'available':'unavailable'}</span><span>U-Net {result.available.segmentation?'available':'unavailable'}</span></div>}
            </motion.div> : <div className="empty-result"><div className="empty-rings"><Activity size={25}/></div><b>Awaiting image input</b><p>Your classification output and dataset scores will appear here once an image is submitted to the live inference API.</p><div className="empty-meta"><span>MODEL</span><b>RESNET18</b><span>CLASSES</span><b>04</b></div></div>}</AnimatePresence>
          </div></div>
          <div className="workbench-bottom"><span><Fingerprint size={14}/> MODEL EXPLORATION</span><span>NO CLINICAL DECISION SUPPORT</span></div>
        </div>
      </div></section>

      <section className="technology section-wrap" id="technology"><div className="section-kicker">03 / UNDER THE SURFACE</div><div className="tech-heading"><h2>Built on research.<br/><em>Designed for discovery.</em></h2><p>A focused collection of computer vision techniques, connected through a clear and exploratory interface.</p></div><div className="tech-list"><div className="tech-row"><span className="tech-count">01</span><div className="tech-main"><h3>ResNet18 <span>Classification</span></h3><p>Transfer learning for four-class brain MRI image categorisation.</p></div><div className="tech-meta"><Cpu size={18}/> DEEP LEARNING</div><ChevronRight/></div><div className="tech-row"><span className="tech-count">02</span><div className="tech-main"><h3>U-Net <span>Segmentation</span></h3><p>Encoder-decoder architecture for pixel-level foreground estimation.</p></div><div className="tech-meta"><Layers3 size={18}/> COMPUTER VISION</div><ChevronRight/></div><div className="tech-row"><span className="tech-count">03</span><div className="tech-main"><h3>Grad-CAM <span>Explainability</span></h3><p>Gradient-based visual maps highlighting influential image regions.</p></div><div className="tech-meta"><Microscope size={18}/> INTERPRETABILITY</div><ChevronRight/></div></div></section>

      <section className="research-band" id="research"><div className="section-wrap research-inner"><div><div className="section-kicker">04 / RESEARCH SNAPSHOT</div><h2>Measured on data.<br/><em>Open about limits.</em></h2><p>Evaluation values below describe the supplied BRISC 2025 test partitions only. They are not evidence of clinical performance or generalisation to other hospitals, scanners or populations.</p><a href="https://github.com/Amirachou/NEUROSCAN-AI" target="_blank" rel="noreferrer" className="research-link">Explore the research repository <ArrowUpRight size={16}/></a></div><div className="metric-stack"><div className="metric-item"><span>CLASSIFICATION ACCURACY</span><strong>98.30<small>%</small></strong><i>1,000 test images · ResNet18</i></div><div className="metric-item"><span>CLASSIFICATION MACRO-F1</span><strong>98.35<small>%</small></strong><i>BRISC 2025 test partition</i></div><div className="metric-item"><span>SEGMENTATION DICE</span><strong>79.03<small>%</small></strong><i>860 test image-mask pairs · U-Net</i></div></div></div></section>

      <section className="closing section-wrap"><div className="closing-mark"><Brain size={26}/></div><div className="section-kicker">A RESEARCH PROJECT BY AMIRA CHOUBANI</div><h2>Curiosity is the<br/><em>beginning of insight.</em></h2><a href="https://github.com/Amirachou/NEUROSCAN-AI" target="_blank" rel="noreferrer" className="button-outline">View source on GitHub <ArrowUpRight size={16}/></a></section>
    </main>
    <footer><a className="brand footer-brand" href="#top"><span className="brand-mark"><Brain size={17}/></span><span>NEUROSCAN<span className="brand-ai"> AI</span><small>AI IMAGING PLATFORM</small></span></a><p>Independent AI research platform · Not intended for clinical use.</p><span className="mono">© 2026 NEUROSCAN AI</span></footer>
    <div className="medical-disclaimer"><FlaskConical size={15}/><span><b>Research & education only.</b> Not a medical device. Do not use for diagnosis, screening, triage or treatment decisions. Model scores are not calibrated clinical probabilities. Do not upload identifiable patient information.</span></div>
  </div>
}
export default App
