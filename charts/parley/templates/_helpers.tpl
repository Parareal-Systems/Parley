{{- /* Labels of one part of the release: (dict "ctx" $ "name" "brain") */ -}}
{{- define "parley.selector" -}}
app.kubernetes.io/name: {{ .name }}
app.kubernetes.io/instance: {{ .ctx.Release.Name }}
{{- end }}
{{- define "parley.labels" -}}
{{ include "parley.selector" . }}
app.kubernetes.io/part-of: parley
app.kubernetes.io/managed-by: {{ .ctx.Release.Service }}
{{- end }}

{{- /* One of Parley's own images: (dict "ctx" $ "name" "brain") */ -}}
{{- define "parley.image" -}}
{{- $tag := required (printf "images.%s is not set: ./ParleyCluster.sh builds the images and fills it in; after that, add --reset-then-reuse-values to helm upgrade" .name) (index .ctx.Values.images .name) -}}
{{ .ctx.Values.images.repository }}/parley-{{ .name }}:{{ $tag }}
{{- end }}

{{- /* A host folder of values.yaml's paths as a volume: (dict "ctx" $ "name" "voices").
       PARLEY_VOICE_DIR in .env takes the place of voice/. type Directory: a missing folder (a disk
       that isn't mounted yet) keeps the pod waiting instead of starting it on an empty one. */ -}}
{{- define "parley.folder" -}}
{{- $path := index .ctx.Values.paths .name -}}
{{- $voice := get (include "parley.setup" .ctx | fromJson) "PARLEY_VOICE_DIR" -}}
{{- if and $voice (hasPrefix "voice/" $path) -}}
{{- $path = printf "%s/%s" (trimSuffix "/" $voice) (trimPrefix "voice/" $path) -}}
{{- end -}}
{{- if not (hasPrefix "/" $path) -}}
{{- $path = printf "%s/%s" (required "dataDir is not set: the folder that holds data/, models/, stt/ and voice/ (--set dataDir=$PWD)" .ctx.Values.dataDir) $path -}}
{{- end -}}
- name: {{ .name | kebabcase }}
  hostPath:
    path: {{ $path }}
    type: Directory
{{- end }}

{{- /* .env (--set-file env=.env) as JSON. NAME= means "not set", as everywhere in Parley. */ -}}
{{- define "parley.env" -}}
{{- $env := dict -}}
{{- range $name, $value := include "parley.lines" .Values.env | fromJson -}}
{{- if $value -}}{{- $_ := set $env $name $value -}}{{- end -}}
{{- end -}}
{{- $env | toJson -}}
{{- end }}

{{- /* The same for what decides how the pods are made, with what the studio's Settings page changed on top
       (--set-file overrides=data/overrides/setup.env). The services read their own changes themselves, so
       the Secret and the pods' environment stay .env's. */ -}}
{{- define "parley.setup" -}}
{{- mergeOverwrite (include "parley.env" . | fromJson) (include "parley.lines" .Values.overrides | fromJson) | toJson -}}
{{- end }}

{{- /* NAME=value lines as JSON. Plain text, nothing in it is run. */ -}}
{{- define "parley.lines" -}}
{{- $env := dict -}}
{{- range $line := splitList "\n" (. | default "") -}}
{{- $start := regexFind `^\s*(export\s+)?[A-Z][A-Z0-9_]*=` $line -}}
{{- if $start -}}
{{- $value := trimPrefix $start $line | trim -}}
{{- if regexMatch `^"[^"]*"\s*(#.*)?$` $value -}}
{{- $value = regexReplaceAll `^"([^"]*)".*$` $value "${1}" -}}
{{- else if regexMatch `^'[^']*'\s*(#.*)?$` $value -}}
{{- $value = regexReplaceAll `^'([^']*)'.*$` $value "${1}" -}}
{{- else -}}
{{- $value = regexReplaceAll `(^|\s+)#.*$` $value "" -}}
{{- end -}}
{{- $_ := set $env (regexReplaceAll `^\s*(export\s+)?|=$` $start "") $value -}}
{{- end -}}
{{- end -}}
{{- $env | toJson -}}
{{- end }}

{{- /* An on/off switch in .env: (dict "ctx" $ "name" "PARLEY_LAN" "default" "off"); "true" or "" */ -}}
{{- define "parley.on" -}}
{{- $word := get (include "parley.setup" .ctx | fromJson) .name | default .default | lower -}}
{{- if has $word (list "on" "1" "true" "yes") -}}
true
{{- else if not (has $word (list "off" "0" "false" "no")) -}}
{{- fail (printf ".env: %s is neither on nor off" .name) -}}
{{- end -}}
{{- end }}

{{- /* PARLEY_DEVICE: gpu or cpu. The images have to match it, which ./ParleyCluster.sh sees to. */ -}}
{{- define "parley.device" -}}
{{- $device := get (include "parley.setup" . | fromJson) "PARLEY_DEVICE" | default "gpu" | lower -}}
{{- if not (has $device (list "gpu" "cpu")) -}}{{- fail ".env: PARLEY_DEVICE is neither gpu nor cpu" -}}{{- end -}}
{{- $device -}}
{{- end }}

{{- /* The pages on this machine's network address (values.yaml, lan; PARLEY_LAN), as JSON: ip, from and
       ports. "{}" when that is off: {{- $lan := include "parley.lan" . | fromJson -}} */ -}}
{{- define "parley.lan" -}}
{{- if or .Values.lan.enabled (include "parley.on" (dict "ctx" . "name" "PARLEY_LAN" "default" "off")) -}}
{{- $ip := .Values.lan.hostIP -}}
{{- range (lookup "v1" "Node" "" "").items -}}
{{- range .status.addresses -}}
{{- if and (not $ip) (eq .type "InternalIP") (not (contains ":" .address)) -}}{{- $ip = .address -}}{{- end -}}
{{- end -}}
{{- end -}}
{{- $ip = required "lan.hostIP is not set, and the node has no IPv4 address to use instead" $ip -}}
{{- $from := .Values.lan.from | default (list (regexReplaceAll `[0-9]+$` $ip "0/24")) -}}
{{- dict "ip" $ip "from" $from "ports" .Values.lan.ports | toJson -}}
{{- else -}}
{}
{{- end -}}
{{- end }}

{{- /* Logs, start and stop of every service, on the management page. Links between the sites start with
       // so they keep the http or https of the page they are on. */ -}}
{{- define "parley.managePage" -}}
//{{ .Values.addresses.manage }}/c/main/deployments?namespace={{ .Release.Namespace }}
{{- end }}

{{- /* The studio's Status page shows these (PARLEY_LINKS). nginx turns the cluster addresses in them
       into the network address for devices that come in there. */ -}}
{{- define "parley.links" -}}
{{- $links := list (dict "label" "Logs, start and stop" "url" (include "parley.managePage" .)
      "note" "Every service: Scale to 0 stops one, 1 starts it") -}}
{{- if .Values.mcp.enabled -}}
{{- $links = append $links (dict "label" "MCP server" "address" (printf "http://%s/mcp" .Values.addresses.mcp) "note" "For other tools") -}}
{{- end -}}
{{- with include "parley.lan" . | fromJson -}}
{{- $links = append $links (dict "label" "On your network" "url" (printf "http://%s:%v/" .ip .ports.home) "note" "This studio, for other devices") -}}
{{- end -}}
{{- $links | toJson -}}
{{- end }}

{{- /* A service's own changes from the studio's Settings page, which the brain writes: the volume, for
       (dict "ctx" $ "name" "voice"). It is mounted at /overrides. */ -}}
{{- define "parley.overrides" -}}
{{- $data := .ctx.Values.paths.data -}}
{{- if not (hasPrefix "/" $data) -}}{{- $data = printf "%s/%s" .ctx.Values.dataDir $data -}}{{- end -}}
- name: {{ .name }}-overrides
  hostPath:
    path: {{ $data }}/overrides/{{ .name }}
    type: Directory
{{- end }}

{{- /* A setting from the .env Secret: (dict "ctx" $ "name" "KEEP_HOURS" "key" "PARLEY_KEEP_HOURS") */ -}}
{{- define "parley.setting" -}}
- name: {{ .name }}
  valueFrom:
    secretKeyRef:
      name: env
      key: {{ .key | default .name }}
      optional: true
{{- end }}

{{- define "parley.appSecurity" -}}
allowPrivilegeEscalation: false
capabilities:
  drop: ["ALL"]
{{- end }}
