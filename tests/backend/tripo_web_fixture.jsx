import React, { useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';

const params = new URLSearchParams(location.search);
// The server of the test says which website this page stands in for and where that one keeps its tasks.
const {site, tasks} = document.getElementById('root').dataset;
const audit = window.fixtureAudit = {
  authInteractions: [], prompts: [], files: [], submissions: [], formats: [],
  exports: 0, staleExports: 0, downloads: 0,
};

function Studio() {
  const [signedIn, signIn] = useState(params.get('wall') !== '1');
  const [mode, setMode] = useState('text');
  const [prompt, setPrompt] = useState('');
  const [file, setFile] = useState(null);
  const [phase, setPhase] = useState('idle');
  const [percent, setPercent] = useState(0);
  const [format, setFormat] = useState('OBJ');

  useEffect(() => {
    // These hooks belong to the test user. The automation uses only ordinary DOM controls.
    window.fixtureSignIn = () => signIn(true);
    window.fixtureFinish = () => setPhase('ready');
    window.fixtureReady = true;
    if (signedIn) return;
    const record = event => audit.authInteractions.push(event.type + ':' + event.target.tagName);
    const events = ['pointerdown', 'click', 'input', 'keydown', 'submit'];
    for (const type of events) document.addEventListener(type, record, true);
    return () => {
      for (const type of events) document.removeEventListener(type, record, true);
    };
  }, [signedIn]);

  useEffect(() => {
    if (phase !== 'running' || params.has('hold')) return;
    const progress = setTimeout(async () => {
      const data = await fetch(tasks + '/local-fixture').then(r => r.json());
      setPercent(data.progress);
    }, 650);
    const finish = setTimeout(() => setPhase('ready'), 2300);
    return () => { clearTimeout(progress); clearTimeout(finish); };
  }, [phase]);

  if (!signedIn) return <main>
    <h1>Sign in to {site}</h1>
    <form onSubmit={event => event.preventDefault()}>
      <label>Email <input type="email" /></label>
      <label>Password <input type="password" /></label>
      <button type="submit">Log in</button>
    </form>
    <iframe title="CAPTCHA verification" src="/challenge" />
  </main>;

  async function submit() {
    audit.submissions.push({ mode, prompt, file });
    await fetch(tasks, { method: 'POST' });
    setPercent(12);
    setPhase('running');
  }

  async function upload(event) {
    const picked = event.target.files[0];
    if (!picked) return;
    const bytes = Array.from(new Uint8Array(await picked.arrayBuffer()));
    const uploaded = { name: picked.name, bytes };
    audit.files.push(uploaded);
    setFile(uploaded);
  }

  return <main>
    <h1>{site}</h1>
    {phase === 'idle' && <>
      <div role="tablist">
        <button role="tab" aria-selected={mode === 'text'} onClick={() => setMode('text')}>Text to 3D</button>
        <button role="tab" aria-selected={mode === 'image'} onClick={() => setMode('image')}>Image to 3D</button>
      </div>
      {params.has('unfamiliar') ? <p>A page the automation does not know</p> : mode === 'text'
        ? <label>Prompt <textarea placeholder="Describe your 3D model" value={prompt}
            onChange={e => { setPrompt(e.target.value); audit.prompts.push(e.target.value); }} /></label>
        : <label>Upload image <input type="file" accept="image/png,image/jpeg" onChange={upload} /></label>}
      <button disabled={mode === 'text' ? !prompt.trim() : !file} onClick={submit}>Generate</button>
    </>}
    {phase === 'running' && <section>
      {params.has('blank') ? <canvas /> : <>
        <div role="status">Generating model {percent}%</div><progress value={percent} max={100} />
      </>}
    </section>}
    <article data-testid="model-card" data-model-id="old">
      <h2>Previous model</h2><canvas width="320" height="140" />
      <button onClick={() => { audit.staleExports++; }}>Export</button>
    </article>
    {['ready', 'export'].includes(phase) && <article data-testid="model-card" data-model-id="new">
      <h2>Generated model</h2><canvas width="320" height="140" />
      <button onClick={() => { audit.exports++; setPhase('export'); }}>Export</button>
    </article>}
    {phase === 'export' && <dialog open aria-label="Export model">
      <label>Format <select value={format}
        onChange={e => { setFormat(e.target.value); audit.formats.push(e.target.value); }}>
        <option>OBJ</option><option>GLB</option>
      </select></label>
      <button disabled={format !== 'GLB'} onClick={() => {
        audit.downloads++;
        const link = document.createElement('a');
        link.href = '/fixture.glb';
        link.download = 'fixture.glb';
        link.click();
      }}>{params.has('changed') ? 'Save to computer' : 'Download'}</button>
    </dialog>}
  </main>;
}

createRoot(document.getElementById('root')).render(<Studio />);
