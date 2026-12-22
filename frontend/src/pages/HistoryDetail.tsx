import { useQuery } from "@tanstack/react-query";
import { ArrowLeft } from "lucide-react";
import { Link, useParams } from "react-router-dom";
import { api } from "@/api/client";
import { PageHeader } from "@/components/Layout";
import { ReportView } from "@/components/ReportView";
import { parseServerDate } from "@/lib/format";
import { Button, Card, ErrorBox, Skeleton } from "@/components/ui";

export default function HistoryDetail() {
  const { id = "" } = useParams();
  const q = useQuery({ queryKey: ["history", "item", id], queryFn: () => api.historyItem(id) });
  return (
    <>
      <PageHeader title="Saved analysis" subtitle={q.data?.created_at ? parseServerDate(q.data.created_at).toLocaleString() : ""}
        action={<Link to="/history"><Button variant="secondary"><ArrowLeft className="size-4" />Back</Button></Link>} />
      {q.isError && <ErrorBox error={q.error} />}
      {q.isPending && <Skeleton className="h-96" />}
      {q.data && (
        <>
          <Card className="mb-4 p-4 text-[15px] leading-relaxed text-ink">{q.data.text}</Card>
          <ReportView report={q.data} />
        </>
      )}
    </>
  );
}
