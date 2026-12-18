FROM node:20-alpine AS build
WORKDIR /app
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM nginx:alpine
RUN apk add --no-cache apache2-utils
COPY frontend/nginx.conf /etc/nginx/conf.d/default.conf
COPY frontend/40-share-auth.sh /docker-entrypoint.d/40-share-auth.sh
RUN chmod +x /docker-entrypoint.d/40-share-auth.sh
COPY --from=build /app/dist /usr/share/nginx/html
EXPOSE 80
