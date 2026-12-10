import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { TooltipProvider } from "@/components/ui/tooltip";
import { AppLayout } from "@/layouts/AppLayout";
import { ChatPage } from "@/pages/ChatPage";
import { DashboardPage } from "@/pages/DashboardPage";
import { DatasetsPage } from "@/pages/DatasetsPage";
import { EvaluationsPage } from "@/pages/EvaluationsPage";
import { ModelsPage } from "@/pages/ModelsPage";
import { RagPage } from "@/pages/RagPage";
import { TrainingPage } from "@/pages/TrainingPage";
import { ApiError } from "@/services/api";

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: 5_000,
      refetchOnWindowFocus: false,
      // Erros 4xx não melhoram com nova tentativa; falhas de rede sim (uma vez).
      retry: (count, err) => !(err instanceof ApiError && err.status < 500) && count < 1,
    },
  },
});

export function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <TooltipProvider delayDuration={300}>
        <BrowserRouter>
          <Routes>
            <Route element={<AppLayout />}>
              <Route index element={<ChatPage />} />
              <Route path="c/:conversationId" element={<ChatPage />} />
              <Route path="models" element={<ModelsPage />} />
              <Route path="datasets" element={<DatasetsPage />} />
              <Route path="datasets/:datasetId" element={<DatasetsPage />} />
              <Route path="training" element={<TrainingPage />} />
              <Route path="training/:jobId" element={<TrainingPage />} />
              <Route path="evaluations" element={<EvaluationsPage />} />
              <Route path="evaluations/:evaluationId" element={<EvaluationsPage />} />
              <Route path="rag" element={<RagPage />} />
              <Route path="dashboard" element={<DashboardPage />} />
              <Route path="*" element={<Navigate to="/" replace />} />
            </Route>
          </Routes>
        </BrowserRouter>
      </TooltipProvider>
    </QueryClientProvider>
  );
}
