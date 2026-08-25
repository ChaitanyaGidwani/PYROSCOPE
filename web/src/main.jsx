import React from 'react'
import { createRoot } from 'react-dom/client'
import { setLoaderOptions } from '@loaders.gl/core'
import './theme.css'
import App from './App'

// deck.gl's loaders.gl fetches its *worker* scripts from unpkg.com on demand.
// Nothing we render triggers that today, but the demo runs with the network
// unplugged and a lazy CDN fetch would hang the map with no visible cause.
// Parsing on the main thread costs nothing at this data volume.
setLoaderOptions({ worker: false, core: { worker: false } })

createRoot(document.getElementById('root')).render(
  <React.StrictMode><App /></React.StrictMode>
)
