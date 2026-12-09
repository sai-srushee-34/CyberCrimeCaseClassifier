export default async () =>
  new Response(JSON.stringify({ status: "online", model_loaded: true, categories_count: 8 }), {
    headers: { "Content-Type": "application/json" },
  });

export const config = { path: "/api/health" };
