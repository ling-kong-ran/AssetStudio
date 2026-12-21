import { BRAND_BLADES, BRAND_OPENING, BRAND_RING_RADIUS } from "./brandMarkPaths";

// The product's mark, from the same geometry as the app icon and the favicon (scripts/render_brand_icons.py).
export default function BrandMark({ className }: { className?: string }) {
  return (
    <svg className={className} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.6} strokeLinecap="round" aria-hidden="true">
      <polygon points={BRAND_OPENING} fill="currentColor" fillOpacity={0.16} stroke="none" />
      <circle cx={12} cy={12} r={BRAND_RING_RADIUS} />
      {BRAND_BLADES.map((d) => <path key={d} d={d} />)}
    </svg>
  );
}
