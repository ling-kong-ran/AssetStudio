# Internal component workflow

## budget
The archived high-poly project remains unchanged. The triangle budget applies to the game derivative and counts every placement. The closest camera distance and the size of a projected surface determine how much of its shape can be seen. A normal map changes surface shading. It cannot change the silhouette, create an opening, or give a moving part more clearance.

## choose
The supplied candidates are the available construction methods. Return the selection. The application starts the work and handles any website session.

## shape
The requested output is a local prototype of the assigned component. The application places its copies, applies their transforms and pivots, and builds neighbouring components separately. Blender (x, y, z) maps to glTF (x, z, -y). Blender front is -Y. This conversion applies to centres and dimensions. Dimensions in the component contract describe the model in space. Dimensions in a picture include the projection.

The geometry check reads surface orientation, edges, openings and coincident faces. A closed solid has outward-facing walls and two faces incident to each edge. Coplanar overlapping faces can flicker. Materials and textures are assigned in a later step. An orbit image named in a change request shows the earlier assembly from the viewpoint that the person annotated for this component.

In an active part build, `model_3d(action="blender_build")` returns `data.geometryComparison` for the current GLB. Its `file` is the drawing, solid mesh and mask difference by camera. Each `contours[view].file` contains the boundaries, their nesting and the panel-to-GLB camera plane transform. The reference and mesh masks are fitted independently. This gives no depth or cross-view correspondence. The opaque pass shows geometry before materials, including surfaces that will be transparent.

`data.scriptSource` identifies the exact source for a successful build in this session. To revise it, `params.script_patch` can replace `params.script`. Supply the source's `sha256` as `baseSha256` and an increasing, non-overlapping `edits` array. Each `{line, remove, text}` replaces `remove` whole lines starting at original line `line` (one-based) with the literal `text`, including its line endings. Zero inserts and empty text deletes. The full resulting script goes through the same checks.

In a part construction session, `data.buildChoice` identifies the source, GLB, drawings and comparison together. After reviewing the comparisons, call `model_3d(action="blender_build", params={"select_build":"<buildChoice>"})` with that receipt alone, even for one trial. The selection is final for this session. UV and materials use that exact build. If an unselected session resumes, use its newly issued receipts.

## module_shape
Each assigned member has its own local frame. The application fits the construction to the member bounds and places the copies from the layout. The projected image axes already include the representative copy's rotation and reflection. The resting orientation is separate from joint travel. A clearance envelope describes the space occupied during that travel.

A loft takes cross-sections along its axis. A sweep transports its cross-section along a spatial path. Its optional sections specify distance along the rounded path, width and depth relative to the nominal section, and absolute rotation in degrees about the tangent. Each control section and each path corner is kept during simplification. Linear interpolation joins consecutive values directly. Smooth interpolation passes through the supplied values without overshooting their extrema. On a loop, the first and last cross-sections share vertices. A bend needs enough room for its inner wall. An inset uses the original cap as the reference for each step's size and offset.

On a sweep, bands assigns finishes between consecutive control sections. A facet assignment follows the same side of the original contour through bends and rotations. A band takes precedence over a facet. If both are null the wall uses the base finish.

A revision refers to the supplied operation indices. An edit preserves the fields it does not name. A finish key can be used by several surfaces or members. A change to the shared value affects all of them. A change to an assignment affects the surface addressed by that operation. The images named in a member's request show the assembly at the frames annotated for that member. On a retry, originalRequest records the requested change and fix records what the last attempt still needs to address.

## mat
The material assignment uses the supplied surface IDs. A tagged material slot covers only its own faces. Base colour is separate from lighting, roughness, metallic response, emission and transparency. The proximity masks near_part and near_material match the exact object or surface IDs and declared tags, including case. Proximity falls from 1 at contact to 0 at the stated distance. A layer that covers no texels has no effect. When provided, previous_masks.json reports each layer’s measured coverage before later layers and the final median base colour of each surface.

When parts.json includes uv, the counts describe the reviewed UV layout at atlasSidePx. summedUvArea counts overlaps. In a material revision with sourceAvailable=true, the optional top-level uvLayout field accepts "current" or "source". Omitting it keeps the current UVs. "source" reruns the selected geometry script and unwraps it before baking, subject to geometry and material binding checks. Authored UVs cannot be replaced this way.

## partreview
The requested verdict is about this component. Its dimensions, contours, topology and surface coverage are checked against the supplied references and measurements. A hidden surface cannot be assessed from a view in which it is occluded. A correction identifies the affected mesh and the observed discrepancy.

## highpoly
The reference, the brief and any explicit changes describe the requested result. The assembly views and the unit views show what was built. A placement correction moves an instance. A profile correction changes the local geometry of all copies of a member. The owner of a discrepancy is the member whose geometry, placement or material needs to change. The layout records the intended contacts, pivots and joint travel.

The turntable uses the model viewer's studio lights and actual GLB materials. The six static diagnostic views use a fixed diffuse light and show shape and base colour. The concept camera render shows the assembly in the reference projection. The studio render, when present, shows the same camera under different lighting. Specular response, transparency and emission are visible in the lit renders. The same surface may appear different under those lights.
