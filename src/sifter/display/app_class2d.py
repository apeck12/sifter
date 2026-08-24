import gradio as gr
import numpy as np
from PIL import Image, ImageOps
from sifter.display.base_class2d import Classification2D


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


def build_app(data: Classification2D, max_display: int = 500):
    sort_choices = ["(none)"] + data.metadata_keys

    with gr.Blocks(title="2D Class Viewer") as demo:
        gr.Markdown("## 2D Classification Viewer\nClick class averages or enter class numbers to select multiple classes.")

        # State: now holds a *set* of selected class indices
        selected_classes = gr.State(value=[])
        # State: tracks which class was most recently selected/clicked;
        # this is the class whose particles are shown on the right.
        active_class = gr.State(value=None)
        # Cache the raw (un-outlined) gallery images/captions so we can
        # cheaply re-render outlines without recomputing the gallery itself.
        raw_class_gallery = gr.State(value=data.class_average_gallery())

        with gr.Row():
            # ── Column 1 : class averages ──────────────────────────────────
            with gr.Column(scale=1):
                gr.Markdown("### Class averages")
                class_gallery = gr.Gallery(
                    value=data.class_average_gallery(),
                    columns=5,
                    height=600,
                    allow_preview=False,
                    label="Classes",
                )
                # Text input to enter/edit selected classes manually
                class_text_input = gr.Textbox(
                    label="Selected classes (comma-separated)",
                    placeholder="e.g. 0, 3, 7",
                    interactive=True,
                )
                clear_btn = gr.Button("Clear selection", variant="secondary")

            # ── Column 2 : particles for the most recently selected class ──
            with gr.Column(scale=1):
                header = gr.Markdown("### Particles\n*Select one or more classes to begin.*")
                with gr.Row():
                    sort_by = gr.Dropdown(
                        sort_choices, value="(none)", label="Order particles by"
                    )
                    descending = gr.Checkbox(value=False, label="Descending")
                particle_gallery = gr.Gallery(
                    columns=6,
                    height=600,
                    allow_preview=True,
                    label="Particles",
                )

        # ── Column 3 : export panel ────────────────────────────────────────
        gr.Markdown("---")
        gr.Markdown("### Export")
        with gr.Row():
            with gr.Column(scale=1):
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
            with gr.Column(scale=1):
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
            n_classes = data.num_classes  # expected attribute on Classification2D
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

        def _render_class_gallery(raw_gallery, class_list: list[int]):
            """
            Build the gallery list to display, outlining any tile whose
            index is in class_list. `raw_gallery` is expected to be a list
            of (image, caption) tuples or plain images, matching whatever
            data.class_average_gallery() returns and whose order corresponds
            to class indices 0..N-1.
            """
            selected_set = set(class_list)
            rendered = []
            for idx, item in enumerate(raw_gallery):
                # Support both (image, caption) tuples and bare images
                if isinstance(item, (tuple, list)):
                    img, caption = item[0], item[1] if len(item) > 1 else None
                else:
                    img, caption = item, None

                if idx in selected_set:
                    img = _outline_image(img)

                rendered.append((img, caption) if caption is not None else img)
            return rendered

        def render_particles(
            class_list: list[int],
            active: int | None,
            sort_key: str,
            desc: bool,
        ):
            """Return (header_markdown, gallery_items) for the active class only."""
            if not class_list:
                return "### Particles\n*Select one or more classes to begin.*", []

            # Fall back to the last (highest-index) selected class if the
            # active class isn't set or is no longer part of the selection.
            if active is None or active not in class_list:
                active = sorted(class_list)[-1]

            key = None if sort_key == "(none)" else sort_key

            n = data.class_population(active)
            imgs = data.particle_gallery_for_class(
                active, sort_by=key, descending=desc, max_display=max_display
            )

            shown = min(len(imgs), max_display)
            gallery_items = imgs[:max_display]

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
                + "."
            )
            return md, gallery_items

        # ── callbacks ──────────────────────────────────────────────────────

        def on_class_select(
            evt: gr.SelectData,
            current_classes: list[int],
            raw_gallery,
            sort_key: str,
            desc: bool,
        ):
            """Toggle a class on/off when its tile is clicked."""
            class_idx: int = evt.index
            updated = list(current_classes)  # copy

            newly_selected = class_idx not in updated
            if newly_selected:
                updated.append(class_idx)
            else:
                updated.remove(class_idx)

            updated = sorted(updated)
            text = _classes_to_text(updated)

            # The clicked class becomes "active" if it was just selected.
            # If it was just deselected, fall back to the last remaining
            # selection (handled inside render_particles).
            new_active = class_idx if newly_selected else None

            md, gallery = render_particles(updated, new_active, sort_key, desc)
            outlined_class_gallery = _render_class_gallery(raw_gallery, updated)

            # Determine the actual active class used for rendering so we can
            # persist it in state (mirrors the fallback logic above).
            if new_active is None or new_active not in updated:
                new_active = sorted(updated)[-1] if updated else None

            return updated, new_active, text, md, gallery, outlined_class_gallery

        def on_text_change(
            text: str,
            raw_gallery,
            sort_key: str,
            desc: bool,
        ):
            """Re-render when the user edits the class-number text box."""
            class_list = _text_to_classes(text)
            new_active = class_list[-1] if class_list else None
            md, gallery = render_particles(class_list, new_active, sort_key, desc)
            outlined_class_gallery = _render_class_gallery(raw_gallery, class_list)
            return class_list, new_active, md, gallery, outlined_class_gallery

        def on_clear(raw_gallery, sort_key: str, desc: bool):
            """Clear all selections."""
            md, gallery = render_particles([], None, sort_key, desc)
            outlined_class_gallery = _render_class_gallery(raw_gallery, [])
            return [], None, "", md, gallery, outlined_class_gallery

        def on_sort_change(
            class_list: list[int], active: int | None, sort_key: str, desc: bool
        ):
            """Re-render particles when sort options change."""
            md, gallery = render_particles(class_list, active, sort_key, desc)
            return md, gallery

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
            inputs=[selected_classes, raw_class_gallery, sort_by, descending],
            outputs=[selected_classes, active_class, class_text_input, header, particle_gallery, class_gallery],
        )

        class_text_input.submit(
            on_text_change,
            inputs=[class_text_input, raw_class_gallery, sort_by, descending],
            outputs=[selected_classes, active_class, header, particle_gallery, class_gallery],
        )

        clear_btn.click(
            on_clear,
            inputs=[raw_class_gallery, sort_by, descending],
            outputs=[selected_classes, active_class, class_text_input, header, particle_gallery, class_gallery],
        )

        for ctrl in (sort_by, descending):
            ctrl.change(
                on_sort_change,
                inputs=[selected_classes, active_class, sort_by, descending],
                outputs=[header, particle_gallery],
            )

        export_btn.click(
            on_export,
            inputs=[selected_classes, particle_name_input, user_id_input, session_id_input],
            outputs=[export_status],
        )

    return demo
