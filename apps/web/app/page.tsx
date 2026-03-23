import { RunDashboard } from '../components/RunDashboard';
import { CatalogResponse } from '../lib/types';

const publicApiBase = process.env.NEXT_PUBLIC_API_URL ?? 'http://localhost:8000';
const serverApiBase = process.env.RL_ATLAS_SERVER_API_URL ?? publicApiBase;

async function fetchCatalog(): Promise<CatalogResponse> {
  const response = await fetch(`${serverApiBase}/catalog`, { cache: 'no-store' });
  if (!response.ok) {
    throw new Error('Failed to fetch catalog');
  }
  return response.json();
}

export default async function HomePage() {
  const catalog = await fetchCatalog();
  return <RunDashboard catalog={catalog} />;
}
