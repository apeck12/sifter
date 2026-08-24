import gradio as gr
from typing import Optional
from sifter.display.base_refine3d import IterativeRefine3D


def build_app(data: IterativeRefine3D) -> gr.Blocks:
    """
    Build a Gradio app for interactively visualizing, selecting, and
    exporting particles from an IterativeRefine3D instance.
    """

    def parse_float(text: str) -> Optional[float]:
        """Convert a text box entry to float, treating empty strings as None."""
        if text is None or str(text).strip() == "":
            return None
        try:
            return float(text)
        except ValueError:
            return None

    def on_curate(xmin_txt, xmax_txt, ymin_txt, ymax_txt, sort_by):
        """ Curate data by defining a bounding box to select in particles. """
        xmin = parse_float(xmin_txt)
        xmax = parse_float(xmax_txt)
        ymin = parse_float(ymin_txt)
        ymax = parse_float(ymax_txt)
        fig, gallery_items, status, idx = data.curate(xmin, xmax, ymin, ymax, sort_by)
        return fig, gallery_items, status, idx

    def on_sort_change(idx, sort_by):
        """ Reorder displayed particles by x or y values. """
        gallery_items, status = data.reorder_gallery(idx, sort_by)
        return gallery_items, status

    def on_export(idx, particle_name, user_id, session_id):
        """ Gather export data and display a summary. """
        if not idx:
            return "⚠️ No selection to export -- click Curate first."
        if not all([particle_name, user_id, session_id]):
            return "⚠️ Please fill in particle_name, user_id, and session_id."

        export_payload = {
            "particle_name": particle_name,
            "user_id": user_id,
            "session_id": session_id,
        }
        try:
            data.export_selection(export_payload, idx)
        except Exception as e:
            return f"Export failed: {e}"

        status_lines = [
            "✅  Exported particle selection to copick:",
            f"  • Particle name : {export_payload['particle_name']}",
            f"  • User ID       : {export_payload['user_id']}",
            f"  • Session ID    : {export_payload['session_id']}",
        ]
        return "\n".join(status_lines)

    with gr.Blocks(title="IterativeRefine3D Curation") as demo:
        gr.Markdown("# Iterative Refine3D — Curation & Export")

        # State: holds the raw selected indices from the last Curate click
        selected_idx = gr.State([])

        # ---------------- Panel 1: reliability metrics plot -------------
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("## 1. Reliability metrics")
                plot = gr.Plot(value=data.plot_scatter(), label="Coordinate vs. orientation discrepancy")

                gr.Markdown("### Select a region")
                with gr.Row():
                    xmin_box = gr.Textbox(label="xmin", placeholder="e.g. 0")
                    xmax_box = gr.Textbox(label="xmax", placeholder="e.g. 10")
                with gr.Row():
                    ymin_box = gr.Textbox(label="ymin", placeholder="e.g. 0")
                    ymax_box = gr.Textbox(label="ymax", placeholder="e.g. 10")

                sort_by = gr.Radio(choices=["x", "y"], value="x", label="Sort gallery by")
                curate_btn = gr.Button("Curate", variant="primary")
                status_box = gr.Textbox(label="Status", interactive=False)

            # ---------------- Panel 2: gallery of thumbnails ------------
            with gr.Column(scale=1):
                gr.Markdown("## 2. Selected particles")
                gallery = gr.Gallery(
                    label="Selected thumbnails",
                    columns=5,
                    height=600,
                    object_fit="contain",
                )

        # ---------------- Panel 3: export -------------------------------
        gr.Markdown("## 3. Export selection")
        with gr.Row():
            particle_name_box = gr.Textbox(label="particle_name")
            user_id_box = gr.Textbox(label="user_id")
            session_id_box = gr.Textbox(label="session_id")
        export_btn = gr.Button("Export selection", variant="stop")
        export_status = gr.Textbox(label="Export status", interactive=False)

        # ---------------- Wiring ------------------------------------
        curate_btn.click(
            fn=on_curate,
            inputs=[xmin_box, xmax_box, ymin_box, ymax_box, sort_by],
            outputs=[plot, gallery, status_box, selected_idx],
        )

        sort_by.change(
            fn=on_sort_change,
            inputs=[selected_idx, sort_by],
            outputs=[gallery, status_box],
        )

        export_btn.click(
            fn=on_export,
            inputs=[selected_idx, particle_name_box, user_id_box, session_id_box],
            outputs=[export_status],
        )

    return demo
