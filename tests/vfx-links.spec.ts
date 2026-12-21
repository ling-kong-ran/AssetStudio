import { expect, test } from "@playwright/test";
import { removeVfxLayer, type VfxLayer, type VfxGraph } from "../src/vfx";
import { boundSource, type Medium } from "../src/vfxMedium";
import { role } from "../src/vfxArt";
import { particleRole } from "../src/vfxAtmosphere";

function layers() {
  const make = (i:number, mode:Medium["mode"]) => ({
    id:"form"+i, visible:true, nodes:[{id:"form"+i}],
    medium:{mode, heading: i * 31},
  } as VfxLayer);
  const result = [make(0,"fault"),make(1,"fault"),make(2,"spall"),make(3,"spark")];
  result[2].medium!.bind={source:"form1",relation:"surface"};
  return result;
}

test("consumers resolve their declared source independently of order and visibility",()=>{
  const all=layers();
  const [a,b,c,d]=all;
  for(const rows of [all,[c,a,d,b],[b,a,c,d]]) {
    expect(boundSource(rows,c)).toBe(b);
    expect(boundSource(rows,d)).toBeUndefined();
    b.visible=false;
    expect(boundSource(rows,c)).toBeUndefined();
    expect(boundSource(rows,c,true)).toBe(b);
    b.visible=true;
  }
  expect(boundSource([a,c,d],c)).toBeUndefined();
  b.medium!.mode="spark";
  expect(boundSource(all,c)).toBeUndefined();
});

test("removing a slot renumbers declared sources without retargeting or mutating the input",()=>{
  const graph={version:1,layers:layers()} as VfxGraph;
  const fresh=removeVfxLayer(graph,"form0");
  expect(fresh.layers[1].medium!.bind!.source).toEqual("form0");
  expect(boundSource(fresh.layers,fresh.layers[1])?.medium!.heading).toEqual(31);
  expect(graph.layers[2].medium!.bind!.source).toEqual("form1");
  const dropped=removeVfxLayer(graph,"form1");
  expect(dropped.layers[1].medium!.bind).toBeUndefined();
  graph.layers[2].locked=true;
  expect(removeVfxLayer(graph,"form1")).toBe(graph);
});

test("non-atlas passes never materialize because other layers exist",()=>{
  for (const [shape,motion] of [["star","wisp"],["star","flare"],["wake","orbit"],
    ["mist","helix"],["ring","front"],["flake","pulse"],["wave","pulse"]]) {
    const layer={shape,motion,layout:"center",visible:true} as VfxLayer;
    for(const visible of [true,false]) {
      const peers = [["coil","orbit"],["halo","front"],["ice","eruption"],["flame","burn"],["mist","billow"]]
        .map(([shape,motion])=>({shape,motion,layout:"center",visible} as VfxLayer));
      for (const rows of [[layer], [layer,...peers],[...peers,layer]]) {
        const graph={version:1,layers:rows} as VfxGraph;
        expect(role(layer,graph)).toBeUndefined();
        expect(particleRole(layer,graph)).toBeUndefined();
        expect(role({...layer,art:"ribbons"},graph)).toBe("ribbons");
        expect(particleRole({...layer,atmosphere:"embers"},graph)).toBe("embers");
      }
    }
  }
});
