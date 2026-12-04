"""Lossless JSON transport: bounded gzip and aliases for identical PNG fields."""
import base64
import gzip
import io
import zlib

IMAGE_FIELDS = ('image', 'raw_image', 'native_image', 'aligned_image', 'reference_image')
ALIAS_KEY = '_image_aliases'
CAPABILITIES = dict(gzip_requests=True, image_aliases=1, png_deltas=1)


def png_image(value):
    from PIL import Image
    if not isinstance(value,str) or not value.startswith('data:image/png;base64,') or len(value)>8*1024*1024:
        raise ValueError('Invalid PNG transport image')
    try:
        raw=base64.b64decode(value.split(',',1)[1],validate=True)
        with Image.open(io.BytesIO(raw)) as image:
            if image.format!='PNG' or image.mode!='RGB' or image.size!=(1024,1024):
                raise ValueError('PNG difference requires native RGB1024 images')
            image.load()
            return image.copy()
    except (OSError,ValueError,Image.DecompressionBombError):
        raise ValueError('Invalid PNG transport image') from None


def png_url(image):
    output=io.BytesIO();image.save(output,format='PNG')
    return 'data:image/png;base64,'+base64.b64encode(output.getvalue()).decode('ascii')


def read_gzip(data, limit):
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as source:
            output = source.read(limit + 1)
    except (OSError, EOFError, zlib.error):
        raise ValueError('Invalid gzip body') from None
    if len(output) > limit:
        raise OverflowError('Decoded body exceeds limit')
    return output


def expand_images(payload):
    output = dict(payload)
    differences=output.pop('_image_deltas',None)
    if differences is not None:
        from PIL import ImageChops
        if not isinstance(differences,dict) or set(differences)!={'image'} or 'image' in output:
            raise ValueError('Invalid PNG difference')
        spec=differences['image']
        if not isinstance(spec,dict) or set(spec)!={'base','png'} or spec['base']!='raw_image':
            raise ValueError('Invalid PNG difference base')
        output['image']=png_url(ImageChops.add_modulo(png_image(output.get('raw_image')),png_image(spec['png'])))
    aliases = output.pop(ALIAS_KEY, {})
    if not isinstance(aliases, dict) or len(aliases) > len(IMAGE_FIELDS):
        raise ValueError('Invalid image aliases')
    for field, original in aliases.items():
        if (field not in IMAGE_FIELDS or original not in IMAGE_FIELDS or
                field in output or original in aliases or field == original):
            raise ValueError('Invalid image alias reference')
        value = output.get(original)
        if not isinstance(value, str) or not value.startswith('data:image/png;base64,'):
            raise ValueError('Missing PNG for image alias')
        output[field] = value
    return output


def compact_images(payload,deltas=False):
    output = expand_images(payload)
    originals, aliases = {}, {}
    for field in IMAGE_FIELDS:
        value = output.get(field)
        if not isinstance(value, str) or not value.startswith('data:image/png;base64,'):
            continue
        if value in originals:
            aliases[field] = originals[value]
            del output[field]
        else:
            originals[value] = field
    if aliases:
        output[ALIAS_KEY] = aliases
    if deltas and 'image' in output and 'raw_image' in output:
        from PIL import ImageChops
        try:
            difference=png_url(ImageChops.subtract_modulo(png_image(output['image']),png_image(output['raw_image'])))
            if len(difference)<len(output['image'])*.8:
                del output['image']
                output['_image_deltas']={'image':{'base':'raw_image','png':difference}}
        except ValueError:pass  # Unsupported images keep the full, unchanged fields.
    return output
