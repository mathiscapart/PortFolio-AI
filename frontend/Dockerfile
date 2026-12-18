# Image du front : export statique Next servi par nginx.
#
# Contexte de build = RACINE du depot, pas frontend/ : la page parcours lit le
# corpus Markdown du RAG (../backend/rag/corpus) au build.
#   docker build -f frontend/Dockerfile --build-arg NEXT_PUBLIC_API_URL=https://<domaine>/api .
#
# NEXT_PUBLIC_API_URL est inlinee dans le JS au build : l'image est propre a un
# domaine. Sans valeur, le build echoue expres (garde-fou de VoiceChat.tsx).

FROM node:22-alpine AS build
WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
COPY backend/rag/corpus/ /app/backend/rag/corpus/
ARG NEXT_PUBLIC_API_URL
ENV NEXT_PUBLIC_API_URL=$NEXT_PUBLIC_API_URL
RUN npm run build

FROM nginx:alpine
COPY --from=build /app/frontend/out/ /usr/share/nginx/html/
