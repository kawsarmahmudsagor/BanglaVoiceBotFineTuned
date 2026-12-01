/** Confirmation text for deleting a run; a done run also loses its trained model. */
export function deleteRunPrompt(id: string, done: boolean): string {
  const what = done ? "its trained model (checkpoints and exports), logs and metrics" : "its checkpoints, logs, metrics and exports";
  return `Delete run ${id}? This removes ${what}. It cannot be undone.`;
}
