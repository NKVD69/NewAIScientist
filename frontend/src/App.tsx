import React from 'react';
import { BrowserRouter as Router, Routes, Route, Navigate } from 'react-router-dom';
import Layout from './components/Layout';
import { SessionProvider } from './state/session';
import Goal from './pages/Goal';
import Scoping from './pages/Scoping';
import Literature from './pages/Literature';
import Hypotheses from './pages/Hypotheses';
import Protocol from './pages/Protocol';
import Analysis from './pages/Analysis';
import Writing from './pages/Writing';

const App = () => (
  <Router>
    <SessionProvider>
      <Routes>
        <Route path="/" element={<Layout />}>
          <Route index element={<Goal />} />
          <Route path="scoping" element={<Scoping />} />
          <Route path="literature" element={<Literature />} />
          <Route path="hypotheses" element={<Hypotheses />} />
          <Route path="protocol" element={<Protocol />} />
          <Route path="analysis" element={<Analysis />} />
          <Route path="writing" element={<Writing />} />
        </Route>
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </SessionProvider>
  </Router>
);

export default App;
