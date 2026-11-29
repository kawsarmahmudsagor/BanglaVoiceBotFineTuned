import type { StudioVideo } from "../types";

/** The six Studio steps a video moves through, shown in the step header. */
export type Step = "import" | "edit" | "preview" | "prepare" | "review" | "export";
export type CutView = "edit" | "preview";

export const STEP_ORDER: Step[] = ["import", "edit", "preview", "prepare", "review", "export"];

export const STEP_LABEL: Record<Step, string> = {
  import: "Import",
  edit: "Edit",
  preview: "Preview",
  prepare: "Prepare",
  review: "Review",
  export: "Export",
};

/**
 * The step the stage shows (spec §4): an upload in flight, no video or a fetching video is Import;
 * awaiting_cut follows the local edit/preview view; queued/running/failed/skipped are Prepare;
 * done is Review, or Export when the user opened it (ignored for any other status).
 */
export function studioStep(video: StudioVideo | null, uploading: boolean, view: CutView, wantExport: boolean): Step {
  if (uploading || !video) return "import";
  switch (video.status) {
    case "fetching":
      return "import";
    case "awaiting_cut":
      return view;
    case "done":
      return wantExport ? "export" : "review";
    default:
      return "prepare";
  }
}
