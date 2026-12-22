import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { StrictMode, Suspense, lazy } from "react";
import { createRoot } from "react-dom/client";
import { Compass } from "lucide-react";
import { BrowserRouter, Link, Route, Routes } from "react-router-dom";
import { Layout } from "@/components/Layout";
import { Button, Empty, Skeleton } from "@/components/ui";
import "./index.css";

// Route-level code splitting: each page is its own JS chunk, loaded on demand.
const OverviewPage = lazy(() => import("@/pages/Overview"));
const AnalyzePage = lazy(() => import("@/pages/Analyze"));
const ComparePage = lazy(() => import("@/pages/Compare"));
const BatchPage = lazy(() => import("@/pages/Batch"));
const LivePage = lazy(() => import("@/pages/Live"));
const HistoryPage = lazy(() => import("@/pages/History"));
const HistoryDetail = lazy(() => import("@/pages/HistoryDetail"));
const ModelsPage = lazy(() => import("@/pages/Models"));

const queryClient = new QueryClient({
  defaultOptions: { queries: { staleTime: 30_000, refetchOnWindowFocus: false, retry: 1 } },
});

const Fallback = () => <div className="space-y-4"><Skeleton className="h-10 w-64" /><Skeleton className="h-64" /></div>;
const NotFound = () => <Empty icon={<Compass className="size-6" />} title="Page not found" action={<Link to="/"><Button variant="secondary">Back to overview</Button></Link>}>That address does not exist.</Empty>;

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <QueryClientProvider client={queryClient}>
      <BrowserRouter>
        <Suspense fallback={<Fallback />}>
          <Routes>
            <Route element={<Layout />}>
              <Route index element={<OverviewPage />} />
              <Route path="analyze" element={<AnalyzePage />} />
              <Route path="compare" element={<ComparePage />} />
              <Route path="batch" element={<BatchPage />} />
              <Route path="batch/:jobId" element={<BatchPage />} />
              <Route path="live" element={<LivePage />} />
              <Route path="history" element={<HistoryPage />} />
              <Route path="history/:id" element={<HistoryDetail />} />
              <Route path="models" element={<ModelsPage />} />
              <Route path="*" element={<NotFound />} />
            </Route>
          </Routes>
        </Suspense>
      </BrowserRouter>
    </QueryClientProvider>
  </StrictMode>,
);
