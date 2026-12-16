// G-buffer used by deferred shading.
//
// Materials that can be shaded in a deferred way are rendered with MODE_RENDER_GBUFFER, which stores
// the output of the material along with the depth, normal/roughness, VoxelGI and motion vectors buffers.
// Lighting is then evaluated once per pixel in a fullscreen pass using MODE_DEFERRED_LIGHTING, which
// reads the material back from the G-buffer and runs the same lighting code as forward shading.
//
// When adding a material feature that isn't stored in the G-buffer, make sure that materials using it are
// rendered with forward shading. See "SceneShaderForwardClustered::ShaderData::uses_deferred_shading()".

// Surface layout:
// - X: Normal (octahedral, 2x16 bits).
// - Y: Geometry normal (octahedral, 2x16 bits).
// - Z: Roughness (10 bits), metallic (7 bits), specular (8 bits), AO light affect (7 bits).
// - W: Instance index + 1 (31 bits, 0 means there's nothing to light), uses Burley diffuse (1 bit).
#define GBUFFER_ROUGHNESS_MAX 1023.0
#define GBUFFER_METALLIC_MAX 127.0
#define GBUFFER_SPECULAR_MAX 254.0 // Allows representing the default value of 0.5 exactly.
#define GBUFFER_AO_LIGHT_AFFECT_MAX 127.0
#define GBUFFER_INSTANCE_INDEX_MASK 0x7FFFFFFFu
#define GBUFFER_DIFFUSE_BURLEY_BIT 0x80000000u

// Highest value that can be stored in a half float.
#define GBUFFER_EMISSION_MAX 65504.0

#ifdef MODE_RENDER_GBUFFER

// Locations 0 to 2 are used by the normal/roughness, VoxelGI and motion vectors buffers.
layout(location = 3) out vec4 gbuffer_albedo_output_buffer; // Albedo (rgb) and AO (a).
layout(location = 4) out uvec4 gbuffer_surface_output_buffer; // See the layout above.
layout(location = 5) out vec4 gbuffer_emission_output_buffer; // Emission (rgb) and screen-space variance of the normal (a).

uint gbuffer_pack_unorm(float p_value, float p_max) {
	return uint(clamp(p_value, 0.0, 1.0) * p_max + 0.5);
}

uvec4 gbuffer_pack_surface(vec3 p_normal, vec3 p_geo_normal, float p_roughness, float p_metallic, float p_specular, float p_ao_light_affect, uint p_instance_index) {
	uvec4 surface;
	surface.x = packSnorm2x16(vec3_to_oct(p_normal) * 2.0 - 1.0);
	surface.y = packSnorm2x16(vec3_to_oct(p_geo_normal) * 2.0 - 1.0);
	surface.z = gbuffer_pack_unorm(p_roughness, GBUFFER_ROUGHNESS_MAX);
	surface.z |= gbuffer_pack_unorm(p_metallic, GBUFFER_METALLIC_MAX) << 10;
	surface.z |= gbuffer_pack_unorm(p_specular, GBUFFER_SPECULAR_MAX) << 17;
	surface.z |= gbuffer_pack_unorm(p_ao_light_affect, GBUFFER_AO_LIGHT_AFFECT_MAX) << 25;
	surface.w = (p_instance_index + 1) & GBUFFER_INSTANCE_INDEX_MASK;
#ifdef DIFFUSE_BURLEY
	surface.w |= GBUFFER_DIFFUSE_BURLEY_BIT;
#endif
	return surface;
}

#endif // MODE_RENDER_GBUFFER

#ifdef MODE_DEFERRED_LIGHTING

// These replace the varyings of the same name, as there is no geometry to interpolate them from.
vec3 vertex_interp;
vec3 normal_interp;
uint instance_index_interp;

vec3 gbuffer_vertex_ddx;
vec3 gbuffer_vertex_ddy;
vec3 gbuffer_albedo;
vec3 gbuffer_normal;
vec3 gbuffer_emission;
float gbuffer_normal_variance;
float gbuffer_ao;
float gbuffer_ao_light_affect;
float gbuffer_roughness;
float gbuffer_metallic;
float gbuffer_specular;
bool gbuffer_diffuse_burley;

// Whether the neighbor used to compute derivatives belongs to a different surface.
bvec2 gbuffer_edge;

float gbuffer_get_depth(ivec2 p_pos) {
	return texelFetch(sampler2D(gbuffer_depth_texture, SAMPLER_NEAREST_CLAMP), p_pos, 0).r;
}

vec3 gbuffer_get_vertex(ivec2 p_pos, float p_depth, mat4 p_inv_projection, vec2 p_pixel_size) {
	vec2 uv = (vec2(p_pos) + 0.5) * p_pixel_size;
	vec4 vertex = p_inv_projection * vec4(uv * 2.0 - 1.0, p_depth, 1.0);
	return vertex.xyz / vertex.w;
}

// Returns the derivative towards the neighbor that is most likely to be part of the same surface.
vec3 gbuffer_get_vertex_derivative(ivec2 p_pos, float p_depth, ivec2 p_offset, ivec2 p_size, mat4 p_inv_projection, vec2 p_pixel_size) {
	vec3 next = gbuffer_get_vertex(p_pos + p_offset, gbuffer_get_depth(p_pos + p_offset), p_inv_projection, p_pixel_size) - vertex_interp;
	vec3 prev = vertex_interp - gbuffer_get_vertex(p_pos - p_offset, gbuffer_get_depth(p_pos - p_offset), p_inv_projection, p_pixel_size);

	vec3 derivative;
	if (any(lessThan(p_pos - p_offset, ivec2(0)))) {
		derivative = next;
	} else if (any(greaterThanEqual(p_pos + p_offset, p_size))) {
		derivative = prev;
	} else {
		derivative = abs(next.z) < abs(prev.z) ? next : prev;
	}

	// If the derivative is much larger than the pixel, the surface is either seen at a grazing angle or thinner than a pixel.
	// In the latter case both neighbors belong to other surfaces, so use the plane defined by the geometry normal instead.
	vec3 pixel = gbuffer_get_vertex(p_pos + p_offset, p_depth, p_inv_projection, p_pixel_size) - vertex_interp;
	float derivative_length2 = dot(derivative, derivative);
	if (!(derivative_length2 < 16.0 * dot(pixel, pixel))) {
		bool orthogonal = p_inv_projection[2][3] == 0.0;
		vec3 ray = orthogonal ? vec3(0.0, 0.0, -1.0) : vertex_interp + pixel;
		vec3 plane_derivative = pixel - ray * (dot(normal_interp, pixel) / dot(normal_interp, ray));
		if (4.0 * dot(plane_derivative, plane_derivative) < derivative_length2) {
			derivative = plane_derivative;
		}
	}

	return derivative;
}

// Returns whether there is a surface to light in this pixel. The G-buffer must be loaded before
// discarding the pixel, as its neighbors need it to compute derivatives.
bool gbuffer_load(mat4 p_inv_projection, vec2 p_pixel_size) {
	ivec2 pos = ivec2(gl_FragCoord.xy);
	uvec4 surface = texelFetch(usampler2D(gbuffer_surface_texture, SAMPLER_NEAREST_CLAMP), pos, 0);
	vec4 albedo_ao = texelFetch(sampler2D(gbuffer_albedo_texture, SAMPLER_NEAREST_CLAMP), pos, 0);
	vec4 emission_variance = texelFetch(sampler2D(gbuffer_emission_texture, SAMPLER_NEAREST_CLAMP), pos, 0);
	uint instance = surface.w & GBUFFER_INSTANCE_INDEX_MASK;

	float depth = gbuffer_get_depth(pos);
	vertex_interp = gbuffer_get_vertex(pos, depth, p_inv_projection, p_pixel_size);
	normal_interp = oct_to_vec3(unpackSnorm2x16(surface.y));
	instance_index_interp = instance - 1;

	ivec2 size = textureSize(sampler2D(gbuffer_depth_texture, SAMPLER_NEAREST_CLAMP), 0);
	gbuffer_vertex_ddx = gbuffer_get_vertex_derivative(pos, depth, ivec2(1, 0), size, p_inv_projection, p_pixel_size);
	gbuffer_vertex_ddy = gbuffer_get_vertex_derivative(pos, depth, ivec2(0, 1), size, p_inv_projection, p_pixel_size);

	gbuffer_albedo = albedo_ao.rgb;
	gbuffer_ao = albedo_ao.a;
	gbuffer_normal = oct_to_vec3(unpackSnorm2x16(surface.x));
	gbuffer_emission = emission_variance.rgb;
	gbuffer_normal_variance = emission_variance.a;
	gbuffer_roughness = float(surface.z & 0x3FFu) / GBUFFER_ROUGHNESS_MAX;
	gbuffer_metallic = float((surface.z >> 10) & 0x7Fu) / GBUFFER_METALLIC_MAX;
	gbuffer_specular = float((surface.z >> 17) & 0xFFu) / GBUFFER_SPECULAR_MAX;
	gbuffer_ao_light_affect = float((surface.z >> 25) & 0x7Fu) / GBUFFER_AO_LIGHT_AFFECT_MAX;
	gbuffer_diffuse_burley = bool(surface.w & GBUFFER_DIFFUSE_BURLEY_BIT);

	// Detect discontinuities between the pixels of the quad: different instances, hard edges and occlusion.
	vec2 instance_delta = vec2(dFdxFine(float(instance)), dFdyFine(float(instance)));
	vec3 normal_ddx = dFdxFine(normal_interp);
	vec3 normal_ddy = dFdyFine(normal_interp);
	vec3 vertex_ddx = dFdxFine(vertex_interp);
	vec3 vertex_ddy = dFdyFine(vertex_interp);
	gbuffer_edge = notEqual(instance_delta, vec2(0.0));
	gbuffer_edge.x = gbuffer_edge.x || dot(normal_ddx, normal_ddx) > 0.04 || dot(vertex_ddx, vertex_ddx) > 4.0 * dot(gbuffer_vertex_ddx, gbuffer_vertex_ddx);
	gbuffer_edge.y = gbuffer_edge.y || dot(normal_ddy, normal_ddy) > 0.04 || dot(vertex_ddy, vertex_ddy) > 4.0 * dot(gbuffer_vertex_ddy, gbuffer_vertex_ddy);

	return instance != 0;
}

// Derivatives are meaningless across surfaces, so they must be ignored there to avoid visible outlines.
#define SURFACE_DDX(m_value) mix(dFdxFine(m_value), vec3(0.0), bvec3(gbuffer_edge.x))
#define SURFACE_DDY(m_value) mix(dFdyFine(m_value), vec3(0.0), bvec3(gbuffer_edge.y))

#else

#define SURFACE_DDX(m_value) dFdx(m_value)
#define SURFACE_DDY(m_value) dFdy(m_value)

#endif // MODE_DEFERRED_LIGHTING
