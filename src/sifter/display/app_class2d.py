import gradio as gr
import numpy as np
from PIL import Image, ImageOps, ImageDraw
from sifter.display.base_class2d import Classification2D
from typing import Optional, Dict, List, Sequence, Union, Tuple


_CLASS_ID_SORT_VALUE = "__class_id__"
_BLANK_TILE = Image.new("RGBA", (1, 1), (0, 0, 0, 0))  # fully transparent 1x1 placeholder


def _outline_image(img, color=(255, 215, 0), width=2):
    """Return a copy of img with a colored border/outline added."""
    if isinstance(img, np.ndarray):
        pil_img = Image.fromarray(img)
    elif isinstance(img, Image.Image):
        pil_img = img.copy()
    else:
        # Assume it's a path or file-like; let PIL open it
        pil_img = Image.open(img)

    if pil_img.mode not in ("RGB", "RGBA"):
        pil_img = pil_img.convert("RGB")

    outlined = ImageOps.expand(pil_img, border=width, fill=color)
    return outlined


def _mark_excluded_image(img, color=(140, 140, 140), width=3):
    """Return a copy of img marked as excluded: a grey outline plus a
    diagonal 'X' overlay, visible even at small thumbnail sizes."""
    if isinstance(img, np.ndarray):
        pil_img = Image.fromarray(img)
    elif isinstance(img, Image.Image):
        pil_img = img.copy()
    else:
        pil_img = Image.open(img)

    if pil_img.mode != "RGBA":
        pil_img = pil_img.convert("RGBA")

    draw = ImageDraw.Draw(pil_img)
    w, h = pil_img.size
    line_color = color + (220,)
    draw.line([(0, 0), (w, h)], fill=line_color, width=max(1, width))
    draw.line([(0, h), (w, 0)], fill=line_color, width=max(1, width))

    return ImageOps.expand(pil_img, border=width, fill=color)


def _pad_gallery(items: list, columns: int) -> list:
    """Pad gallery items with invisible placeholders so the count is a
    multiple of `columns`, preventing Gradio from stretching real tiles
    to fill a partially empty row."""
    remainder = len(items) % columns
    if remainder == 0 or not items:
        return items
    pad_count = columns - remainder
    return items + [(_BLANK_TILE, "")] * pad_count


def build_app(
    data: Classification2D,
    max_display: int = 500,
    initial_templates: Optional[List[Tuple[str, Optional[str]]]] = None,
    initial_nrot: int = 1000,
    initial_max_shift: int = 1,
):
    for path, label in (initial_templates or []):
        try:
            data.compare_to_template(
                path, nrot=initial_nrot, max_shift=initial_max_shift, ref_label=label,
            )
            print(f"Compared class averages against reference volume: "
                  f"{path} (label={label or '<auto>'})")
        except Exception as e:
            print(f"⚠️  Failed to compare against reference volume '{path}': {e}")

    sort_choices = ["(none)"] + data.metadata_keys

    def _class_sort_dropdown_choices():
        """Dropdown choices for sorting the class-average gallery:
        ascending class_id, plus one descending-CC option per reference
        volume compared so far."""
        return [("Class ID (ascending)", _CLASS_ID_SORT_VALUE)] + [
            (f"CC: {label} (descending)", label) for label in data.reference_labels
        ]

    def _ref_label_from_sort_value(sort_value: str):
        return None if (not sort_value or sort_value == _CLASS_ID_SORT_VALUE) else sort_value

    with gr.Blocks(title="2D Class Viewer") as demo:
        gr.Markdown("## 2D Classification Viewer\nClick class averages or enter class numbers to select multiple classes.")

        # State: now holds a *set* of selected class indices (actual class_ids)
        selected_classes = gr.State(value=[])
        # State: tracks which class was most recently selected/clicked;
        # this is the class whose particles/templates are shown below/right.
        active_class = gr.State(value=None)
        # Cache the raw (un-outlined) gallery images/captions so we can
        # cheaply re-render outlines without recomputing the gallery itself.
        raw_class_gallery = gr.State(value=data.class_average_gallery(ref_label=None))
        # Maps gallery position -> actual class_id for the *current* sort mode.
        class_order = gr.State(value=data.display_order(ref_label=None))
        # Maps particle-gallery position -> global particle index for the
        # currently displayed class, so clicks can be mapped back to the
        # correct particle for exclusion toggling.
        particle_order = gr.State(value=[])

        with gr.Row():
            # ── Column 1 : class averages (top) + particles (below) ────────
            with gr.Column(scale=1):
                gr.Markdown("### Class averages")
                class_sort_dropdown = gr.Dropdown(
                    choices=_class_sort_dropdown_choices(),
                    value=_CLASS_ID_SORT_VALUE,
                    label="Sort classes by",
                )
                class_gallery = gr.Gallery(
                    value=data.class_average_gallery(ref_label=None),
                    columns=5,
                    height=600,
                    object_fit="contain",
                    allow_preview=False,
                    elem_id="class-gallery",
                    #label="Classes",
                    show_label=False,
                )
                # Text input to enter/edit selected classes manually
                class_text_input = gr.Textbox(
                    label="Selected classes (comma-separated)",
                    placeholder="e.g. 0, 3, 7",
                    interactive=True,
                )
                clear_btn = gr.Button("Clear selection", variant="secondary")

                gr.Markdown("---")

                header = gr.Markdown("### Particles\n*Select one or more classes to begin.*")
                with gr.Row():
                    sort_by = gr.Dropdown(
                        sort_choices, value="(none)", label="Order particles by"
                    )
                    descending = gr.Checkbox(value=False, label="Descending")
                particle_gallery = gr.Gallery(
                    columns=5,
                    height=600,
                    allow_preview=False,
                    label="Particles",
                )

            # ── Column 2 : template matches/metadata (top) + export (below) ─
            with gr.Column(scale=1):
                gr.Markdown("### Template matches & metadata")
                with gr.Row():
                    ref_volume_input = gr.Textbox(
                        label="Reference volume path",
                        placeholder="/path/to/reference.mrc",
                    )
                    ref_label_input = gr.Textbox(
                        label="Label (optional)",
                        placeholder="defaults to filename",
                    )
                with gr.Row():
                    nrot_input = gr.Number(value=1000, precision=0, label="# rotations")
                    max_shift_input = gr.Number(value=1, precision=0, minimum=0, label="Max shift (px)")
                compare_btn = gr.Button("Compare to reference volume", variant="secondary")
                reference_status = gr.Textbox(label="Status", interactive=False, lines=2)

                gr.Markdown("**Best-matching projections (per reference)**")
                template_gallery = gr.Gallery(
                    columns=5,              # match class_gallery's columns so tiles are the same size
                    height=220,             # only affects viewport height, not tile size
                    object_fit="contain",   # match class_gallery's image scaling behavior
                    allow_preview=False,
                    elem_id="template-gallery",
                    show_label=False,
                )
                template_md = gr.Markdown(
                    "*Select a class to see its metadata and template matches.*"
                )

                gr.Markdown("---")

                gr.Markdown("### Export")
                particle_name_input = gr.Textbox(
                    label="Particle name", placeholder="Enter particle name"
                )
                user_id_input = gr.Textbox(
                    label="User ID", placeholder="Enter user ID"
                )
                session_id_input = gr.Textbox(
                    label="Session ID", placeholder="Enter session ID"
                )
                export_btn = gr.Button("Export", variant="primary")
                export_status = gr.Textbox(
                    label="Export status", interactive=False, lines=5
                )
                
        # ── helpers ────────────────────────────────────────────────────────

        def _classes_to_text(class_list: list[int]) -> str:
            """Convert a sorted list of class indices to a display string."""
            return ", ".join(str(c) for c in sorted(class_list))

        def _text_to_classes(text: str) -> list[int]:
            """
            Parse a comma-separated string of class indices.
            Invalid tokens are silently ignored.
            """
            valid: list[int] = []
            n_classes = data.n_classes
            for token in text.split(","):
                token = token.strip()
                if token == "":
                    continue
                try:
                    idx = int(token)
                except ValueError:
                    continue
                if 0 <= idx < n_classes:
                    valid.append(idx)
            return sorted(set(valid))

        def _render_class_gallery(raw_gallery, order, class_list: list[int]):
            """
            Build the gallery list to display, outlining any tile whose
            *actual class_id* (via `order[position]`) is in class_list.
            """
            selected_set = set(class_list)
            rendered = []
            for pos, item in enumerate(raw_gallery):
                # Support both (image, caption) tuples and bare images
                if isinstance(item, (tuple, list)):
                    img, caption = item[0], item[1] if len(item) > 1 else None
                else:
                    img, caption = item, None

                actual_id = order[pos] if pos < len(order) else pos
                if actual_id in selected_set:
                    img = _outline_image(img)

                rendered.append((img, caption) if caption is not None else img)
            return rendered

        def _rebuild_class_gallery(sort_value: str):
            """Recompute (raw_gallery, order) for the given sort dropdown value."""
            ref_label = _ref_label_from_sort_value(sort_value)
            raw_gallery = data.class_average_gallery(ref_label=ref_label)
            order = data.display_order(ref_label=ref_label)
            return raw_gallery, order

        def render_particles(
            class_list: list[int],
            active: int | None,
            sort_key: str,
            desc: bool,
        ):
            """Return (header_markdown, gallery_items) for the active class only."""
            if not class_list:
                return "### Particles\n*Select one or more classes to begin.*", [], []

            if active is None or active not in class_list:
                active = sorted(class_list)[-1]

            key = None if sort_key == "(none)" else sort_key

            n = data.class_population(active)
            idx = data.particle_indices_for_class(active, sort_by=key, descending=desc)
            idx = idx[:max_display]
            imgs = data.particle_gallery_for_class(
                active, sort_by=key, descending=desc, max_display=max_display
            )

            gallery_items = []
            for pos, (img, cap) in enumerate(imgs):
                global_idx = int(idx[pos]) if pos < len(idx) else None
                if global_idx is not None and data.is_particle_excluded(global_idx):
                    img = _mark_excluded_image(img)
                    cap = f"{cap}  [excluded]"
                gallery_items.append((img, cap))            
            shown = min(len(imgs), max_display)

            other_classes = sorted(c for c in class_list if c != active)
            context_str = (
                f" (other selected classes: {', '.join(str(c) for c in other_classes)})"
                if other_classes
                else ""
            )

            md = (
                f"### Particles — Class {active}{context_str}\n"
                f"Showing {shown} of {n} particles"
                + (f", ordered by **{key}**" if key else "")
                + ".  Click a particle to mark/unmark it for exclusion from export."
            )
            return md, gallery_items, [int(i) for i in idx]

        def render_templates(active: int | None):
            """Return (gallery_items, markdown) of best-matching template
            projections + metadata for the active class."""
            if active is None:
                return [], "*Select a class to see its metadata and template matches.*"

            c = data.get_class(active)
            gallery_items = [
                (t.template_image, f"{ref}: {t.cc_value:.3f}")
                for ref, t in c.templates.items()
            ]
            gallery_items = _pad_gallery(gallery_items, columns=5)

            md_lines = [
                f"**Class {c.class_id}**",
                f"- Number of particles: {c.num_particles}",
            ]
            if c.templates:
                md_lines.append("- CC scores by reference:")
                for ref, t in c.templates.items():
                    md_lines.append(f"  - `{ref}`: {t.cc_value:.3f}")
            else:
                md_lines.append("- No reference volumes compared yet.")
            return gallery_items, "\n".join(md_lines)

        # ── callbacks ──────────────────────────────────────────────────────

        def on_class_select(
            evt: gr.SelectData,
            current_classes: list[int],
            raw_gallery,
            order,
            sort_key: str,
            desc: bool,
        ):
            """Toggle a class on/off when its tile is clicked."""
            pos: int = evt.index
            class_idx = order[pos] if pos < len(order) else pos
            updated = list(current_classes)  # copy

            newly_selected = class_idx not in updated
            if newly_selected:
                updated.append(class_idx)
            else:
                updated.remove(class_idx)

            updated = sorted(updated)
            text = _classes_to_text(updated)

            new_active = class_idx if newly_selected else None

            md, gallery, p_order = render_particles(updated, new_active, sort_key, desc)
            outlined_class_gallery = _render_class_gallery(raw_gallery, order, updated)

            if new_active is None or new_active not in updated:
                new_active = sorted(updated)[-1] if updated else None

            tmpl_gallery, tmpl_md = render_templates(new_active)

            return (
                updated, new_active, text, md, gallery, p_order, outlined_class_gallery,
                tmpl_gallery, tmpl_md,
            )

        def on_text_change(
            text: str,
            raw_gallery,
            order,
            sort_key: str,
            desc: bool,
        ):
            """Re-render when the user edits the class-number text box."""
            class_list = _text_to_classes(text)
            new_active = class_list[-1] if class_list else None
            md, gallery, p_order = render_particles(class_list, new_active, sort_key, desc)
            outlined_class_gallery = _render_class_gallery(raw_gallery, order, class_list)
            tmpl_gallery, tmpl_md = render_templates(new_active)
            return class_list, new_active, md, gallery, p_order, outlined_class_gallery, tmpl_gallery, tmpl_md

        def on_clear(raw_gallery, order, sort_key: str, desc: bool):
            """Clear all selections."""
            md, gallery, p_order = render_particles([], None, sort_key, desc)
            outlined_class_gallery = _render_class_gallery(raw_gallery, order, [])
            tmpl_gallery, tmpl_md = render_templates(None)
            return [], None, "", md, gallery, p_order, outlined_class_gallery, tmpl_gallery, tmpl_md

        def on_sort_change(
            class_list: list[int], active: int | None, sort_key: str, desc: bool
        ):
            """Re-render particles when sort options change."""
            md, gallery, p_order = render_particles(class_list, active, sort_key, desc)
            return md, gallery, p_order

        def on_class_sort_mode_change(sort_value: str, selected_list: list[int]):
            """Rebuild the class-average gallery/order using the newly
            selected sort mode (class_id ascending, or CC descending for a
            specific reference), preserving outlines for selected classes."""
            raw_gallery, order = _rebuild_class_gallery(sort_value)
            outlined = _render_class_gallery(raw_gallery, order, selected_list)
            return raw_gallery, order, outlined

        def on_compare_to_reference(
            ref_path: str,
            ref_label: str,
            nrot,
            max_shift,
            selected_list: list[int],
            active: int | None,
            sort_value: str,
        ):
            """Run compare_to_template against a newly supplied reference volume,
            then refresh the sort-dropdown choices, the class gallery (using
            whatever sort mode is currently selected), and the template panel
            for the currently active class."""
            ref_path = (ref_path or "").strip()
            if not ref_path:
                return (
                    gr.update(), gr.update(), gr.update(), gr.update(),
                    gr.update(), gr.update(),
                    "⚠️  Please provide a path to a reference volume.",
                )

            label = (ref_label or "").strip() or None
            try:
                data.compare_to_template(
                    ref_path,
                    nrot=int(nrot) if nrot else 1000,
                    max_shift=int(max_shift) if max_shift else 1,
                    ref_label=label,
                )
            except Exception as e:
                return (
                    gr.update(), gr.update(), gr.update(), gr.update(),
                    gr.update(), gr.update(),
                    f"❌  Error comparing to reference volume: {e}",
                )

            raw_gallery, order = _rebuild_class_gallery(sort_value)
            outlined_class_gallery = _render_class_gallery(raw_gallery, order, selected_list)
            tmpl_gallery, tmpl_md = render_templates(active)
            sort_dropdown_update = gr.update(choices=_class_sort_dropdown_choices(), value=sort_value)

            status = f"✅  Compared classes against reference volume:\n{ref_path}"
            return (
                raw_gallery, order, outlined_class_gallery, sort_dropdown_update,
                tmpl_gallery, tmpl_md, status,
            )

        def on_particle_select(
            evt: gr.SelectData,
            order: list[int],
            class_list: list[int],
            active: int | None,
            sort_key: str,
            desc: bool,
        ):
            """Toggle exclusion for the clicked particle, then re-render."""
            pos: int = evt.index
            if pos >= len(order):
                return gr.update(), gr.update(), order

            global_idx = order[pos]
            data.toggle_particle_exclusion(global_idx)

            md, gallery, new_order = render_particles(class_list, active, sort_key, desc)
            return md, gallery, new_order

        def on_export(
            class_list: list[int],
            particle_name: str,
            user_id: str,
            session_id: str,
        ):
            """
            Gather export data and display a summary.
            Replace / extend this function to call your downstream handler.
            """
            if not class_list:
                return "⚠️  No classes selected — nothing to export."
            if not particle_name.strip():
                return "⚠️  Please enter a particle name before exporting."
            if not user_id.strip():
                return "⚠️  Please enter a user ID before exporting."
            if not session_id.strip():
                return "⚠️  Please enter a session ID before exporting."

            export_payload = {
                "particle_name": particle_name.strip(),
                "user_id": user_id.strip(),
                "session_id": session_id.strip(),
                "selected_classes": sorted(class_list),
            }

            data.export_selection(export_payload)

            status_lines = [
                "✅  Exported particle selection to copick:",
                f"  • Particle name : {export_payload['particle_name']}",
                f"  • User ID       : {export_payload['user_id']}",
                f"  • Session ID    : {export_payload['session_id']}",
                f"  • Classes       : {export_payload['selected_classes']}",
            ]
            return "\n".join(status_lines)

        # ── wire up events ─────────────────────────────────────────────────

        class_gallery.select(
            on_class_select,
            inputs=[selected_classes, raw_class_gallery, class_order, sort_by, descending],
            outputs=[
                selected_classes, active_class, class_text_input, header,
                particle_gallery, particle_order, class_gallery, template_gallery, template_md,
            ],
        )

        class_text_input.submit(
            on_text_change,
            inputs=[class_text_input, raw_class_gallery, class_order, sort_by, descending],
            outputs=[
                selected_classes, active_class, header, particle_gallery, particle_order,
                class_gallery, template_gallery, template_md,
            ],
        )

        clear_btn.click(
            on_clear,
            inputs=[raw_class_gallery, class_order, sort_by, descending],
            outputs=[
                selected_classes, active_class, class_text_input, header,
                particle_gallery, particle_order, class_gallery, template_gallery, template_md,
            ],
        )

        for ctrl in (sort_by, descending):
            ctrl.change(
                on_sort_change,
                inputs=[selected_classes, active_class, sort_by, descending],
                outputs=[header, particle_gallery, particle_order],
            )

        particle_gallery.select(
            on_particle_select,
            inputs=[particle_order, selected_classes, active_class, sort_by, descending],
            outputs=[header, particle_gallery, particle_order],
        )

        class_sort_dropdown.change(
            on_class_sort_mode_change,
            inputs=[class_sort_dropdown, selected_classes],
            outputs=[raw_class_gallery, class_order, class_gallery],
        )

        compare_btn.click(
            on_compare_to_reference,
            inputs=[
                ref_volume_input, ref_label_input, nrot_input, max_shift_input,
                selected_classes, active_class, class_sort_dropdown,
            ],
            outputs=[
                raw_class_gallery, class_order, class_gallery, class_sort_dropdown,
                template_gallery, template_md, reference_status,
            ],
        )

        export_btn.click(
            on_export,
            inputs=[selected_classes, particle_name_input, user_id_input, session_id_input],
            outputs=[export_status],
        )

    return demo
