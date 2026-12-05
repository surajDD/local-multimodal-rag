import { useGetMeQuery } from './services/api';
import { useAppSelector } from './store/hooks';
import { AuthGateway } from './components/AuthGateway';
import { Workspace } from './components/Workspace';

export default function App() {
  const { isLoading } = useGetMeQuery();
  const user = useAppSelector((state) => state.auth.user);
  const initialized = useAppSelector((state) => state.auth.initialized);

  if (isLoading && !initialized) {
    return (
      <div className="min-h-screen bg-surface flex items-center justify-center text-on-surface-variant font-label-md text-label-md">
        <div className="flex items-center gap-2.5">
          <span className="w-2 h-2 rounded-full bg-primary animate-pulse" />
          <span>Initializing Synthetix Local RAG Gateway...</span>
        </div>
      </div>
    );
  }

  if (!user) {
    return <AuthGateway />;
  }

  return <Workspace />;
}
