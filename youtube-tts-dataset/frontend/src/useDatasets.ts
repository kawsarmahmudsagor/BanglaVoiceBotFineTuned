import { useCallback, useEffect, useState } from "react";
import { listDatasets } from "./api";
import { readStored, writeStored } from "./storage";
import type { DatasetSummary } from "./types";

export interface Datasets {
  datasets: DatasetSummary[];
  dataset: DatasetSummary | null;
  datasetId: string | null;
  selectDataset: (id: string | null) => void;
  reloadDatasets: () => Promise<DatasetSummary[] | null>;
  onDatasetCreated: (id: string) => Promise<void>;
  loadError: string | null;
}

/** The dataset list and the selected dataset (persisted under `ytds.dataset`), shared by both apps. */
export function useDatasets(): Datasets {
  const [datasets, setDatasets] = useState<DatasetSummary[]>([]);
  const [datasetId, setDatasetId] = useState<string | null>(() => readStored("ytds.dataset"));
  const [loadError, setLoadError] = useState<string | null>(null);

  const selectDataset = useCallback((id: string | null) => {
    setDatasetId(id);
    writeStored("ytds.dataset", id ?? "");
  }, []);

  const reloadDatasets = useCallback(async () => {
    try {
      const list = await listDatasets();
      setDatasets(list);
      setLoadError(null);
      return list;
    } catch (e) {
      setLoadError(e instanceof Error ? e.message : String(e));
      return null;
    }
  }, []);

  useEffect(() => {
    void reloadDatasets().then((list) => {
      if (!list) return;
      setDatasetId((id) => (id && list.some((d) => d.id === id) ? id : list.at(-1)?.id ?? null));
    });
  }, [reloadDatasets]);

  const onDatasetCreated = useCallback(
    async (id: string) => {
      await reloadDatasets();
      selectDataset(id);
    },
    [reloadDatasets, selectDataset],
  );

  const dataset = datasets.find((d) => d.id === datasetId) ?? null;
  return { datasets, dataset, datasetId, selectDataset, reloadDatasets, onDatasetCreated, loadError };
}
