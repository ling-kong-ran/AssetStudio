import React, {useEffect, useState} from 'react';
import {createRoot} from 'react-dom/client';

const cell = {borderBottom: '1px solid #cdb', padding: '8px 14px', width: 190};

function Garden() {
  const [works, setWorks] = useState([]);
  const [text, setText] = useState('');
  const [picture, setPicture] = useState(null);
  const [format, setFormat] = useState('obj');
  useEffect(() => {
    let timer;
    async function follow() {
      const next = await (await fetch('/api/works')).json();
      setWorks(next);
      timer = setTimeout(follow, next.some(work => work.done < 100) ? 200 : 900);
    }
    follow();
    return () => clearTimeout(timer);
  }, []);
  async function choose(event) {
    const [file] = event.target.files;
    if (file) setPicture({name: file.name, bytes: [...new Uint8Array(await file.arrayBuffer())]});
  }
  return <div style={{font: '16px sans-serif', background: '#f6f4ea', color: '#332', padding: 24, minHeight: 700}}>
    <nav><a href="/" aria-current="page">{WORDS.works}</a> <a href="https://talk.elsewhere.test/">{WORDS.talk}</a> <span>{WORDS.left} 300</span></nav>
    <table><tbody>{works.map(work => <tr key={work.id}>
      <td style={cell}>{work.text}</td>
      <td style={cell}>{work.done < 100 ? `${WORDS.busy} ${work.done}%` : '✓'}</td>
      <td style={cell}>{work.done >= 100 && <button onClick={() => window.open(`/works/${work.id}/save?format=${format}`)}>{WORDS.save}</button>}</td>
    </tr>)}</tbody></table>
    <section style={{position: 'fixed', right: 20, bottom: 20, width: 380, background: '#fff', padding: 20}}>
      <p><label style={{textDecoration: 'underline'}}>{WORDS.picture}<input type="file" accept="image/png,image/jpeg" style={{display: 'none'}} onChange={choose} /></label> {picture?.name}</p>
      <p><label>{WORDS.tell}<br /><textarea style={{width: 340, height: 70}} value={text} onChange={event => setText(event.target.value)} /></label></p>
      <p><label>{WORDS.format} <select value={format} onChange={event => setFormat(event.target.value)}><option value="obj">OBJ</option><option value="glb">GLB</option></select></label></p>
      <button disabled={!text && !picture} onClick={() => {
        void fetch('/api/works', {method: 'POST', body: JSON.stringify({text, picture})});
        setText('');
      }}>{WORDS.start} · {WORDS.cost}</button>
    </section>
  </div>;
}

createRoot(document.getElementById('root')).render(<Garden />);
