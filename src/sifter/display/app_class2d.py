import gradio as gr
from sifter.display.base_class2d import Classification2D


def build_app(data: Classification2D, max_display: int = 500):
    sort_choices = ["(none)"] + data.metadata_keys

    with gr.Blocks(title="2D Class Viewer") as demo:
        gr.Markdown("## 2D Classification Viewer\nClick class averages or enter class numbers to select multiple classes.")

        # State: now holds a *set* of selected class indices
        selected_classes = gr.State(value=[])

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

            # ── Column 2 : particles for selected classes ──────────────────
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

        def render_particles(class_list: list[int], sort_key: str, desc: bool):
            """Return (header_markdown, gallery_items) for the current selection."""
            if not class_list:
                return "### Particles\n*Select one or more classes to begin.*", []

            key = None if sort_key == "(none)" else sort_key

            # Collect particles across all selected classes
            all_images: list = []
            total_count = 0
            for class_idx in sorted(class_list):
                n = data.class_population(class_idx)
                total_count += n
                # Respect max_display budget across all classes proportionally;
                # for simplicity we let each class contribute up to max_display
                # and cap the combined gallery afterwards.
                imgs = data.particle_gallery_for_class(
                    class_idx, sort_by=key, descending=desc, max_display=max_display
                )
                all_images.extend(imgs)

            shown = min(len(all_images), max_display)
            combined_gallery = all_images[:max_display]

            class_str = ", ".join(str(c) for c in sorted(class_list))
            md = (
                f"### Particles — Class{'es' if len(class_list) > 1 else ''} "
                f"{class_str}\n"
                f"Showing {shown} of {total_count} particles"
                + (f", ordered by **{key}**" if key else "")
                + "."
            )
            return md, combined_gallery

        # ── callbacks ──────────────────────────────────────────────────────

        def on_class_select(
            evt: gr.SelectData,
            current_classes: list[int],
            sort_key: str,
            desc: bool,
        ):
            """Toggle a class on/off when its tile is clicked."""
            class_idx: int = evt.index
            updated = list(current_classes)  # copy

            if class_idx in updated:
                updated.remove(class_idx)
            else:
                updated.append(class_idx)

            updated = sorted(updated)
            text = _classes_to_text(updated)
            md, gallery = render_particles(updated, sort_key, desc)
            return updated, text, md, gallery

        def on_text_change(
            text: str,
            sort_key: str,
            desc: bool,
        ):
            """Re-render when the user edits the class-number text box."""
            class_list = _text_to_classes(text)
            md, gallery = render_particles(class_list, sort_key, desc)
            return class_list, md, gallery

        def on_clear(sort_key: str, desc: bool):
            """Clear all selections."""
            md, gallery = render_particles([], sort_key, desc)
            return [], "", md, gallery

        def on_sort_change(class_list: list[int], sort_key: str, desc: bool):
            """Re-render particles when sort options change."""
            md, gallery = render_particles(class_list, sort_key, desc)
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
            inputs=[selected_classes, sort_by, descending],
            outputs=[selected_classes, class_text_input, header, particle_gallery],
        )

        class_text_input.submit(
            on_text_change,
            inputs=[class_text_input, sort_by, descending],
            outputs=[selected_classes, header, particle_gallery],
        )

        clear_btn.click(
            on_clear,
            inputs=[sort_by, descending],
            outputs=[selected_classes, class_text_input, header, particle_gallery],
        )

        for ctrl in (sort_by, descending):
            ctrl.change(
                on_sort_change,
                inputs=[selected_classes, sort_by, descending],
                outputs=[header, particle_gallery],
            )

        export_btn.click(
            on_export,
            inputs=[selected_classes, particle_name_input, user_id_input, session_id_input],
            outputs=[export_status],
        )

    return demo
